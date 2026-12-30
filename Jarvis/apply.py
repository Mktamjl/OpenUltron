"""Run from the repo root: rename to Jarvis, allow Pilot on Android 9, add background "Hey Jarvis"."""
import pathlib, re, urllib.request

APP = pathlib.Path("android/src-tauri/gen/android/app")
MAIN = APP / "src/main"
PKG = MAIN / "java/com/ultron/phone"

def edit(path, pattern, repl, required=True):
    text = path.read_text(encoding="utf-8")
    new, n = re.subn(pattern, repl, text)
    if required and not n:
        raise SystemExit(f"STOP: nothing matched {pattern!r} in {path}")
    path.write_text(new, encoding="utf-8")
    return n

# 1. Pilot on Android 9
edit(PKG / "PilotPlugin.kt",
     r"(SDK_INT\s*(?:>=|<)\s*)(?:30\b|(?:android\.os\.)?Build\.VERSION_CODES\.R\b)", r"\g<1>28")

# 2. Visible name (identifiers such as UltronPage and OpenUltron are left alone)
name = r"\bUltron\b"
edit(MAIN / "res/values/strings.xml", name, "Jarvis")
for f in [*pathlib.Path("frontend/src").rglob("*.ts*"), *MAIN.rglob("*.xml")]:
    edit(f, name, "Jarvis", required=False)

# 3. Wake word service and its on/off switch
(PKG / "WakeService.kt").write_text(r'''package com.ultron.phone

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.*
import android.content.Intent
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Build
import android.os.Bundle
import android.os.IBinder
import android.util.Log
import java.nio.FloatBuffer

class WakeService : Service(), Application.ActivityLifecycleCallbacks {
    companion object { @Volatile var running = false }
    private var worker: Thread? = null
    private val env = OrtEnvironment.getEnvironment()
    private lateinit var mel: OrtSession
    private lateinit var embed: OrtSession
    private lateinit var wake: OrtSession

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        running = true
        if (Build.VERSION.SDK_INT >= 26) {
            getSystemService(NotificationManager::class.java).createNotificationChannel(
                NotificationChannel("wake", "Wake word", NotificationManager.IMPORTANCE_LOW))
        }
        val builder = if (Build.VERSION.SDK_INT >= 26) Notification.Builder(this, "wake")
                      else Notification.Builder(this)
        startForeground(7, builder.setContentTitle("Jarvis is listening")
            .setContentText("Say \"Hey Jarvis\"")
            .setSmallIcon(android.R.drawable.ic_btn_speak_now).build())
        fun load(n: String) = env.createSession(assets.open("wake/$n").use { it.readBytes() })
        mel = load("melspectrogram.onnx")
        embed = load("embedding_model.onnx")
        wake = load("hey_jarvis_v0.1.onnx")
        application.registerActivityLifecycleCallbacks(this)
        listen()
    }

    private fun run(s: OrtSession, data: FloatArray, vararg shape: Long): Any =
        OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape).use { t ->
            s.run(mapOf(s.inputNames.first() to t)).use { it[0].value }
        }

    @Suppress("UNCHECKED_CAST", "MissingPermission")
    private fun listen() {
        if (worker != null) return
        worker = Thread {
            val min = AudioRecord.getMinBufferSize(16000, AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT)
            val rec = AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, 16000,
                AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(min, 12800))
            try {
                rec.startRecording()
                val chunk = ShortArray(1280)
                val audio = FloatArray(1760)
                val mels = ArrayDeque(List(76) { FloatArray(32) { 1f } })
                val feats = ArrayDeque(List(16) { FloatArray(96) })
                var skip = 25
                while (!Thread.currentThread().isInterrupted) {
                    var got = 0
                    while (got < chunk.size) {
                        val n = rec.read(chunk, got, chunk.size - got)
                        if (n <= 0) throw IllegalStateException("microphone read failed: $n")
                        got += n
                    }
                    audio.copyInto(audio, 0, 1280, 1760)
                    for (i in chunk.indices) audio[480 + i] = chunk[i].toFloat()
                    val frames = (run(mel, audio, 1, 1760)
                        as Array<Array<Array<FloatArray>>>)[0][0]
                    for (f in frames) {
                        mels.addLast(FloatArray(32) { f[it] / 10f + 2f })
                        mels.removeFirst()
                    }
                    val window = FloatArray(76 * 32)
                    mels.forEachIndexed { i, f -> f.copyInto(window, i * 32) }
                    val e = (run(embed, window, 1, 76, 32, 1)
                        as Array<Array<Array<FloatArray>>>)[0][0][0]
                    feats.addLast(e.copyOf())
                    feats.removeFirst()
                    val input = FloatArray(16 * 96)
                    feats.forEachIndexed { i, f -> f.copyInto(input, i * 96) }
                    val score = (run(wake, input, 1, 16, 96) as Array<FloatArray>)[0][0]
                    if (skip > 0) skip-- else if (score > 0.5f) {
                        skip = 40
                        startActivity(Intent(this, MainActivity::class.java).addFlags(
                            Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_REORDER_TO_FRONT))
                    }
                }
            } catch (e: Exception) {
                Log.e("JarvisWake", "listening stopped", e)
            } finally {
                rec.release()
            }
        }.also { it.start() }
    }

    private fun pause() {
        worker?.interrupt()
        worker?.join(1000)
        worker = null
    }

    // Free the microphone while the app itself is on screen.
    override fun onActivityResumed(a: Activity) { if (a is MainActivity) pause() }
    override fun onActivityStopped(a: Activity) { if (a is MainActivity) listen() }
    override fun onActivityCreated(a: Activity, b: Bundle?) {}
    override fun onActivityStarted(a: Activity) {}
    override fun onActivityPaused(a: Activity) {}
    override fun onActivitySaveInstanceState(a: Activity, b: Bundle) {}
    override fun onActivityDestroyed(a: Activity) {}

    override fun onDestroy() {
        application.unregisterActivityLifecycleCallbacks(this)
        pause()
        running = false
        super.onDestroy()
    }
}
''')

(PKG / "WakeToggleActivity.kt").write_text('''package com.ultron.phone

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.widget.Toast

class WakeToggleActivity : Activity() {
    override fun onCreate(state: Bundle?) {
        super.onCreate(state)
        if (WakeService.running) {
            stopService(Intent(this, WakeService::class.java))
            done("Hey Jarvis is off")
        } else if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            start()
        } else {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 1)
        }
    }

    override fun onRequestPermissionsResult(code: Int, p: Array<out String>, results: IntArray) {
        if (results.firstOrNull() == PackageManager.PERMISSION_GRANTED) start()
        else done("Microphone permission is needed")
    }

    private fun start() {
        val i = Intent(this, WakeService::class.java)
        if (Build.VERSION.SDK_INT >= 26) startForegroundService(i) else startService(i)
        done("Hey Jarvis is on")
    }

    private fun done(text: String) {
        Toast.makeText(this, text, Toast.LENGTH_SHORT).show()
        finish()
    }
}
''')

manifest = MAIN / "AndroidManifest.xml"
perms = "".join(f'<uses-permission android:name="android.permission.{p}" />\n    '
                for p in ["FOREGROUND_SERVICE", "FOREGROUND_SERVICE_MICROPHONE"])
edit(manifest, r"<application\b", perms + "<application")
edit(manifest, r"</application>", '''    <service android:name=".WakeService" android:exported="false"
            android:foregroundServiceType="microphone" />
        <activity android:name=".WakeToggleActivity" android:exported="true" android:label="Jarvis Wake"
            android:theme="@android:style/Theme.Translucent.NoTitleBar">
            <intent-filter>
                <action android:name="android.intent.action.MAIN" />
                <category android:name="android.intent.category.LAUNCHER" />
            </intent-filter>
        </activity>
    </application>''')

gradle = APP / "build.gradle.kts"
gradle.write_text(gradle.read_text() +
    '\ndependencies {\n    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")\n}\n')

models = MAIN / "assets/wake"
models.mkdir(parents=True, exist_ok=True)
for m in ["melspectrogram.onnx", "embedding_model.onnx", "hey_jarvis_v0.1.onnx"]:
    urllib.request.urlretrieve(
        "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/" + m, models / m)
print("Jarvis changes applied")
