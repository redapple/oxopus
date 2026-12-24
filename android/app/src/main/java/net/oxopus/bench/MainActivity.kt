package net.oxopus.bench

import android.app.Activity
import android.content.Intent
import android.graphics.Typeface
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Bundle
import android.view.WindowManager
import android.widget.*
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.concurrent.thread

class MainActivity : Activity() {
    private lateinit var log: TextView
    private lateinit var pick: Button
    private lateinit var players: LinearLayout
    private lateinit var bitrate: EditText
    @Volatile private var generation = 0
    @Volatile private var position = 0L // frames, kept when switching versions

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(24, 24, 24, 24) }
        bitrate = EditText(this).apply { setText("128"); hint = "kb/s"; inputType = 2 }
        pick = Button(this).apply {
            text = "Choose a FLAC file"
            setOnClickListener {
                startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*"), 1)
            }
        }
        players = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        log = TextView(this).apply { typeface = Typeface.MONOSPACE; textSize = 12f; setTextIsSelectable(true) }
        root.addView(TextView(this).apply { text = "Bitrate (kb/s)" })
        listOf(bitrate, pick, players, log).forEach { root.addView(it) }
        setContentView(ScrollView(this).apply { addView(root); fitsSystemWindows = true })
    }

    override fun onActivityResult(request: Int, result: Int, data: Intent?) {
        val uri = data?.data ?: return
        if (result != RESULT_OK) return
        val kbps = (bitrate.text.toString().toIntOrNull() ?: 128).coerceIn(16, 510)
        stopAudio(); position = 0
        players.removeAllViews(); log.text = ""; pick.isEnabled = false
        thread {
            try {
                File(cacheDir, "in.flac").outputStream().use { o -> contentResolver.openInputStream(uri)!!.use { it.copyTo(o) } }
                bench(kbps * 1000)
            } catch (e: Exception) {
                say("ERROR: ${e.message}")
            }
            runOnUiThread { pick.isEnabled = true }
        }
    }

    private fun say(s: String) = runOnUiThread { log.append(s + "\n") }
    private fun path(name: String) = File(cacheDir, name).absolutePath

    private fun run(program: String, vararg args: String, pin: Boolean = true, env: Map<String, String> = emptyMap()): String {
        val cmd = mutableListOf("${applicationInfo.nativeLibraryDir}/lib$program.so", *args)
        fun exec(c: List<String>): Pair<Int, String> {
            val p = ProcessBuilder(c).redirectErrorStream(true).apply { environment().putAll(env) }.start()
            val out = p.inputStream.bufferedReader().readText().trim()
            return p.waitFor() to out
        }
        var (code, out) = if (pin && canPin) exec(listOf("taskset", BIG_CORES) + cmd) else exec(cmd)
        if (code != 0 && out.contains("taskset")) {
            // the fast cores can be offline (hot or power saving): run unpinned
            say("WARNING: could not pin to the fast cores, timings are less reliable")
            canPin = false
            val r = exec(cmd); code = r.first; out = r.second
        }
        if (code != 0) throw RuntimeException("$program exit $code: ${out.takeLast(300)}")
        return out
    }

    private var canPin = true

    private fun bench(rate: Int) {
        val pcm = path("in.f32")
        say("Converting FLAC to 48 kHz stereo float...")
        run("ffmpeg_cli", "-y", "-v", "error", "-i", path("in.flac"), "-ac", "2", "-ar", "48000", "-f", "f32le", pcm, pin = false)
        val seconds = File(pcm).length() / (48000.0 * 8)
        say("%.1f s of audio, %d kb/s, CBR, complexity 10, 20 ms".format(seconds, rate / 1000))
        listOf("ref.pkts", "opus_c.pkts", "opus_neon.pkts", "oxopus.pkts", "oxopus_fast.pkts", "ffmpeg.pkts").forEach { File(cacheDir, it).delete() }
        canPin = try { ProcessBuilder("taskset", BIG_CORES, "true").start().waitFor() == 0 } catch (e: Exception) { false }
        say(if (canPin) "pinned to cores mask $BIG_CORES" else "NOT pinned (taskset refused)")
        addPlayer("original", "in.f32")

        val r = rate.toString()
        // the decoders' input must exist before the encode section runs
        run("enc_opus_neon", pcm, "2", r, "10", "rld", "cbr", "1", path("ref.pkts"), pin = false)
        val names = listOf("opus_c", "opus_neon", "oxopus", "oxopus_fast")
        val all = listOf("opus_c", "opus_neon", "oxopus", "ffmpeg")
        val msRe = Regex("([0-9.]+) ms")
        fun ms(res: String) = msRe.find(res)!!.groupValues[1].toDouble()

        // Interleaved: one pass of every codec per round, so heat and order affect all alike.
        say("\nENCODE (best of $REPS rounds, interleaved)")
        val encBest = HashMap<String, Double>()
        val encSize = HashMap<String, String>()
        for (round in 1..REPS) {
            say("round $round/$REPS ...")
            for (name in names) {
                try {
                    // oxopus_fast: same binary, fast preset (CELT packets match stock libopus NEON)
                    val prog = if (name == "oxopus_fast") "enc_oxopus" else "enc_$name"
                    val env = if (name == "oxopus_fast") mapOf("OXOPUS_FAST" to "1") else emptyMap()
                    val res = run(prog, pcm, "2", r, "10", "rld", "cbr", "1", path("$name.pkts"), env = env)
                    encBest[name] = minOf(encBest[name] ?: 1e18, ms(res))
                    encSize[name] = res.substringAfterLast("x ")
                } catch (e: Exception) { say("$name: ${e.message}") }
            }
            Thread.sleep(PAUSE_MS)
        }
        for (name in names) encBest[name]?.let {
            say("%-10s %8.1f ms %5.0fx  %s".format(name, it, seconds * 1000 / it, encSize[name]))
            try {
                run("refdec", path("$name.pkts"), path("$name.f32"), pin = false)
                addPlayer("$name encode", "$name.f32")
            } catch (e: Exception) { say("$name decode-for-playback: ${e.message}") }
        }
        run("enc_opus_neon", pcm, "2", r, "10", "rld", "cbr", "1", path("ref.pkts"), pin = false)

        say("\nDECODE (same libopus packets, best of $REPS rounds, interleaved)")
        val decBest = HashMap<String, Double>()
        for (round in 1..REPS) {
            for (name in all) {
                try {
                    decBest[name] = minOf(decBest[name] ?: 1e18, ms(run("dec_$name", path("ref.pkts"), "1")))
                } catch (e: Exception) { say("$name: ${e.message}") }
            }
            Thread.sleep(PAUSE_MS)
        }
        for (name in all) decBest[name]?.let { say("%-10s %8.1f ms %5.0fx".format(name, it, seconds * 1000 / it)) }
        val ref = File(path("opus_c.pkts"))
        val ox = File(path("oxopus.pkts"))
        if (ref.exists() && ox.exists()) {
            say("oxopus packets identical to libopus plain C: ${ref.readBytes().contentEquals(ox.readBytes())}")
        }
        val neon = File(path("opus_neon.pkts"))
        val oxFast = File(path("oxopus_fast.pkts"))
        if (neon.exists() && oxFast.exists()) {
            say("oxopus_fast packets identical to libopus NEON: ${neon.readBytes().contentEquals(oxFast.readBytes())}")
        }


        say("\nFFMPEG ENCODE (experimental encoder, 1 run, may be slow)")
        try {
            val out = path("ffmpeg.pkts")
            say("%-10s %s".format("ffmpeg", run("enc_ffmpeg", pcm, "2", r, "1", out).lines().last()))
            run("refdec", out, path("ffmpeg.f32"), pin = false)
            addPlayer("ffmpeg encode", "ffmpeg.f32")
        } catch (e: Exception) { say("ffmpeg: ${e.message}") }
        say("\nDone. Timings drift if the phone is hot; run twice.")
    }

    private fun addPlayer(label: String, file: String) = runOnUiThread {
        if (players.childCount == 0) players.addView(Button(this).apply { text = "Stop"; setOnClickListener { stopAudio(); position = 0 } })
        players.addView(Button(this).apply { text = "Play $label"; setOnClickListener { play(File(cacheDir, file)) } })
    }

    private fun stopAudio() { generation++ }

    // Streams f32 stereo, resuming where the previous version was (codec delay is not compensated).
    private fun play(file: File) {
        val mine = ++generation
        thread {
            val t = AudioTrack.Builder()
                .setAudioAttributes(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).build())
                .setAudioFormat(AudioFormat.Builder().setSampleRate(48000).setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO).build())
                .setBufferSizeInBytes(48000).build()
            t.play()
            RandomAccessFile(file, "r").use { f ->
                if (position * 8 >= f.length()) position = 0
                f.seek(position * 8)
                val bytes = ByteArray(8 * 960)
                val floats = FloatArray(2 * 960)
                while (generation == mine) {
                    val n = f.read(bytes)
                    if (n < 8) break
                    ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(floats)
                    t.write(floats, 0, n / 8 * 2, AudioTrack.WRITE_BLOCKING)
                    position += n / 8
                }
            }
            t.stop(); t.release()
        }
    }

    override fun onDestroy() { stopAudio(); super.onDestroy() }

    companion object {
        const val REPS = 5
        const val PAUSE_MS = 3000L
        const val BIG_CORES = "c0" // cpu6-7: the S10e's two fastest cores
    }
}
