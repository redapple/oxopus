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
    private lateinit var rateMode: Spinner
    private lateinit var application: Spinner
    @Volatile private var generation = 0
    @Volatile private var position = 0L // frames, kept when switching versions

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val root = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL; setPadding(24, 24, 24, 24) }
        bitrate = EditText(this).apply { setText("128"); hint = "kb/s"; inputType = 2 }
        rateMode = spinner(RATE_MODES.map { it.second })
        application = spinner(APPLICATIONS.map { it.second })
        pick = Button(this).apply {
            text = "Choose a FLAC file"
            setOnClickListener {
                startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*"), 1)
            }
        }
        players = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        log = TextView(this).apply { typeface = Typeface.MONOSPACE; textSize = 12f; setTextIsSelectable(true) }
        root.addView(TextView(this).apply { text = "Bitrate (kb/s)" })
        listOf(bitrate, rateMode, application, pick, players, log).forEach { root.addView(it) }
        setContentView(ScrollView(this).apply { addView(root); fitsSystemWindows = true })
    }

    private fun spinner(items: List<String>) = Spinner(this).apply {
        adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, items)
    }

    override fun onActivityResult(request: Int, result: Int, data: Intent?) {
        val uri = data?.data ?: return
        if (result != RESULT_OK) return
        val kbps = (bitrate.text.toString().toIntOrNull() ?: 128).coerceIn(16, 510)
        val mode = RATE_MODES[rateMode.selectedItemPosition].first
        val app = APPLICATIONS[application.selectedItemPosition].first
        stopAudio(); position = 0
        players.removeAllViews(); log.text = ""; pick.isEnabled = false
        thread {
            try {
                File(cacheDir, "in.flac").outputStream().use { o -> contentResolver.openInputStream(uri)!!.use { it.copyTo(o) } }
                bench(kbps * 1000, mode, app)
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

    private fun bench(rate: Int, mode: String, app: String) {
        val pcm = path("in.f32")
        say("Converting FLAC to 48 kHz stereo float...")
        run("ffmpeg_cli", "-y", "-v", "error", "-i", path("in.flac"), "-ac", "2", "-ar", "48000", "-f", "f32le", pcm, pin = false)
        val seconds = File(pcm).length() / (48000.0 * 8)
        say("%.1f s of audio, %d kb/s, %s, %s, complexity 10, 20 ms".format(seconds, rate / 1000, mode.uppercase(), app))
        listOf("ref.pkts", "opus_approx.pkts", "opus_c.pkts", "opus_neon.pkts", "oxopus.pkts", "oxopus_fast.pkts", "opus1.pkts", "ffmpeg.pkts").forEach { File(cacheDir, it).delete() }
        canPin = try { ProcessBuilder("taskset", BIG_CORES, "true").start().waitFor() == 0 } catch (e: Exception) { false }
        say(if (canPin) "pinned to cores mask $BIG_CORES" else "NOT pinned (taskset refused)")
        addPlayer("original", "in.f32")
        flacDecode(seconds)

        val r = rate.toString()
        // the decoders' input must exist before the encode section runs
        run("enc_opus_neon", pcm, "2", r, "10", app, mode, "1", path("ref.pkts"), pin = false)
        val names = listOf("opus_c", "opus_neon", "oxopus", "oxopus_fast", "opus1")
        val all = listOf("opus_c", "opus_neon", "oxopus", "opus1", "ffmpeg")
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
                    val res = if (name == "opus1") {
                        run("cmp_opus1", "enc", "opus1", pcm, "2", r, "10", mode, "1", path("$name.pkts"), env = mapOf("OPUS_APP" to app))
                    } else {
                        run(prog, pcm, "2", r, "10", app, mode, "1", path("$name.pkts"), env = env)
                    }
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
        run("enc_opus_neon", pcm, "2", r, "10", app, mode, "1", path("ref.pkts"), pin = false)

        say("\nDECODE (same libopus packets, best of $REPS rounds, interleaved)")
        val decBest = HashMap<String, Double>()
        for (round in 1..REPS) {
            for (name in all) {
                try {
                    val res = if (name == "opus1") run("cmp_opus1", "dec", "opus1", path("ref.pkts"), "1")
                        else run("dec_$name", path("ref.pkts"), "1")
                    // the opus1 harness counts refused packets instead of failing
                    if (name == "opus1" && !res.endsWith("errs=0")) throw RuntimeException(res)
                    decBest[name] = minOf(decBest[name] ?: 1e18, ms(res))
                } catch (e: Exception) { say("$name: ${e.message}") }
            }
            Thread.sleep(PAUSE_MS)
        }
        for (name in all) decBest[name]?.let { say("%-10s %8.1f ms %5.0fx".format(name, it, seconds * 1000 / it)) }
        fun same(a: String, b: String) {
            val x = File(path("$a.pkts"))
            val y = File(path("$b.pkts"))
            if (x.exists() && y.exists()) say("$a = $b packets: ${x.readBytes().contentEquals(y.readBytes())}")
        }
        say("")
        same("oxopus", "opus_c")
        same("oxopus_fast", "opus_neon") // fast uses fixed-point SILK: may differ unless all CELT
        // opus1's reference is the FLOAT_APPROX build: encoded once, not timed
        run("enc_opus_approx", pcm, "2", r, "10", app, mode, "1", path("opus_approx.pkts"), pin = false)
        same("opus1", "opus_approx") // false whenever SILK is used: opus1's is fixed-point
        run("refdec_approx", path("ref.pkts"), path("ref_approx.f32"), pin = false)
        run("cmp_opus1", "dec", "opus1", path("ref.pkts"), "1", path("ref_opus1.f32"), pin = false)
        val decodeSame = File(path("ref_approx.f32")).readBytes().contentEquals(File(path("ref_opus1.f32")).readBytes())
        say("opus1 = opus_approx samples: $decodeSame")
        say("libopus modes chosen: ${modes("ref.pkts")}")

        say("\nFFMPEG ENCODE (experimental encoder, 1 run, may be slow)")
        try {
            val out = path("ffmpeg.pkts")
            say("%-10s %s".format("ffmpeg", run("enc_ffmpeg", pcm, "2", r, "1", out).lines().last()))
            run("refdec", out, path("ffmpeg.f32"), pin = false)
            addPlayer("ffmpeg encode", "ffmpeg.f32")
        } catch (e: Exception) { say("ffmpeg: ${e.message}") }
        say("\nDone. Timings drift if the phone is hot; run twice.")
    }

    // oxopus's own FLAC decoder against libFLAC: whole file from memory, one core, MD5 check off.
    private fun flacDecode(seconds: Double) {
        say("\nFLAC DECODE (your file, best of $REPS rounds, interleaved)")
        val names = listOf("libflac", "oxopus")
        val best = HashMap<String, Double>()
        val samples = HashMap<String, String>()
        for (round in 1..REPS) {
            for (name in names) {
                try {
                    val res = run("dec_flac_$name", path("in.flac"), "1")
                    best[name] = minOf(best[name] ?: 1e18, res.substringBefore(" ms").toDouble())
                    samples[name] = res.substringAfter(" ms  ")
                } catch (e: Exception) { say("$name: ${e.message}") }
            }
            Thread.sleep(PAUSE_MS)
        }
        for (name in names) best[name]?.let { say("%-10s %8.1f ms %5.0fx".format(name, it, seconds * 1000 / it)) }
        samples["oxopus"]?.let { say(it.substringBefore("  samples=")) }
        if (samples.size == 2) say("oxopus = libflac samples: ${samples["oxopus"] == samples["libflac"]}")
    }

    // Share of packets per coding mode, from the config number in each packet's first byte.
    private fun modes(file: String): String {
        val b = File(path(file)).readBytes()
        val count = IntArray(3)
        var i = 0
        while (i + 4 < b.size) {
            val len = ByteBuffer.wrap(b, i, 4).order(ByteOrder.LITTLE_ENDIAN).int
            val config = (b[i + 4].toInt() and 0xff) shr 3
            count[if (config < 12) 0 else if (config < 16) 1 else 2]++
            i += 4 + len
        }
        val total = maxOf(count.sum(), 1)
        return listOf("SILK", "hybrid", "CELT").mapIndexed { k, n -> "%s %.0f%%".format(n, 100.0 * count[k] / total) }.joinToString(", ")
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
        val RATE_MODES = listOf("cbr" to "CBR", "vbr" to "VBR", "cvbr" to "Constrained VBR")
        val APPLICATIONS = listOf("audio" to "Auto speech/music", "rld" to "Low delay (CELT only)")
        const val REPS = 5
        const val PAUSE_MS = 3000L
        const val BIG_CORES = "c0" // cpu6-7: the S10e's two fastest cores
    }
}
