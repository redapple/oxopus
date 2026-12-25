// Windows front end for the codec benchmark: the same steps as the Android app's MainActivity.kt.
// Every codec is its own program in bin\; this window runs them and collects their timings.
// C# 7 / .NET Framework 4 (part of Windows 10 and 11), built with mcs or csc.
// Unattended: opus-bench.exe --run in.flac log.txt [kbps [cbr|vbr|cvbr [audio|rld]]]
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Media;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;

class OpusBench : Form
{
    static readonly CultureInfo Inv = CultureInfo.InvariantCulture;
    const int Reps = 5, PauseMs = 1000;

    readonly string bin = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "bin");
    readonly string work = Path.Combine(Path.GetTempPath(), "opus-bench-" + Process.GetCurrentProcess().Id);

    readonly NumericUpDown bitrate = new NumericUpDown { Minimum = 6, Maximum = 510, Value = 128, Width = 60 };
    readonly ComboBox rateMode = Combo("CBR", "VBR", "Constrained VBR");
    readonly ComboBox application = Combo("Auto speech/music", "Low delay (CELT only)");
    readonly ComboBox core = Combo();
    readonly Button pick = new Button { Text = "Choose a FLAC file...", AutoSize = true };
    readonly Button copy = new Button { Text = "Copy log", AutoSize = true };
    readonly FlowLayoutPanel players = new FlowLayoutPanel { Dock = DockStyle.Top, AutoSize = true };
    readonly TextBox log = new TextBox { Multiline = true, ReadOnly = true, Dock = DockStyle.Fill, ScrollBars = ScrollBars.Both, WordWrap = false, Font = new Font("Consolas", 10f), BackColor = Color.White };

    readonly StringBuilder text = new StringBuilder();
    int pinned = -1; // logical CPU, -1 = not pinned
    string autoLog;  // set by --run

    static ComboBox Combo(params string[] items)
    {
        var c = new ComboBox { DropDownStyle = ComboBoxStyle.DropDownList, Width = 160 };
        c.Items.AddRange(items);
        if (items.Length > 0) c.SelectedIndex = 0;
        return c;
    }

    OpusBench()
    {
        Text = "Opus bench";
        ClientSize = new Size(860, 640);
        AllowDrop = true;

        core.Width = 110;
        core.Items.Add("not pinned");
        for (int i = 0; i < Math.Min(Environment.ProcessorCount, 64); i++) core.Items.Add("CPU " + i);
        // not CPU 0, which takes most interrupts; CPU 2 is another physical core when SMT is on
        core.SelectedIndex = Environment.ProcessorCount > 2 ? 3 : 0;

        var top = new FlowLayoutPanel { Dock = DockStyle.Top, AutoSize = true, Padding = new Padding(4) };
        top.Controls.AddRange(new Control[] { Caption("kb/s"), bitrate, rateMode, application, Caption("run on"), core, pick, copy });
        Controls.Add(log);
        Controls.Add(players);
        Controls.Add(top);

        pick.Click += (s, e) =>
        {
            using (var d = new OpenFileDialog { Filter = "FLAC files (*.flac)|*.flac|All files|*.*" })
                if (d.ShowDialog(this) == DialogResult.OK) Start(d.FileName);
        };
        copy.Click += (s, e) => { if (log.TextLength > 0) Clipboard.SetText(log.Text); };
        DragEnter += (s, e) => { if (e.Data.GetDataPresent(DataFormats.FileDrop)) e.Effect = DragDropEffects.Copy; };
        DragDrop += (s, e) => { var f = e.Data.GetData(DataFormats.FileDrop) as string[]; if (f != null && f.Length > 0 && pick.Enabled) Start(f[0]); };
        FormClosed += (s, e) => { StopAudio(); try { Directory.Delete(work, true); } catch { } };
    }

    static Label Caption(string s) { return new Label { Text = s, AutoSize = true, Margin = new Padding(8, 7, 0, 0) }; }

    void Start(string file)
    {
        StopAudio();
        position = 0;
        players.Controls.Clear();
        log.Clear();
        text.Length = 0;
        pick.Enabled = false;
        int rate = (int)bitrate.Value * 1000;
        string mode = new[] { "cbr", "vbr", "cvbr" }[rateMode.SelectedIndex];
        string app = application.SelectedIndex == 0 ? "audio" : "rld";
        pinned = core.SelectedIndex - 1;
        new Thread(() =>
        {
            bool ok = true;
            try
            {
                Directory.CreateDirectory(work);
                File.Copy(file, Path.Combine(work, "in.flac"), true);
                Bench(rate, mode, app);
            }
            catch (Exception e) { ok = false; Say("ERROR: " + e.Message); }
            Ui(() =>
            {
                pick.Enabled = true;
                if (autoLog == null) return;
                File.WriteAllText(autoLog, text.ToString());
                Environment.ExitCode = ok ? 0 : 1;
                Close();
            });
        }) { IsBackground = true }.Start();
    }

    void Ui(Action a) { try { BeginInvoke(a); } catch (InvalidOperationException) { } } // window closed
    void Say(string s) { Ui(() => { text.Append(s).Append("\r\n"); log.AppendText(s + "\r\n"); }); }
    void Say(string f, params object[] a) { Say(string.Format(Inv, f, a)); }
    string In(string name) { return Path.Combine(work, name); }

    // Runs bin\program.exe in the work folder (so the C programs only ever see plain ASCII names).
    string Run(string program, string args, bool pin = true, string envName = null, string envValue = null)
    {
        var psi = new ProcessStartInfo(Path.Combine(bin, program + ".exe"), args)
        {
            UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = work,
            RedirectStandardOutput = true, RedirectStandardError = true
        };
        // the user's own environment must not change what is measured
        foreach (var k in new[] { "OXOPUS_FAST", "OXOPUS_STOCK", "OXOPUS_SILK_FIXED", "OXOPUS_NO_SIMD", "OPUS_APP" })
            psi.EnvironmentVariables.Remove(k);
        if (envName != null) psi.EnvironmentVariables[envName] = envValue;
        var output = new StringBuilder();
        using (var p = new Process { StartInfo = psi })
        {
            DataReceivedEventHandler add = (s, e) => { if (e.Data != null) lock (output) output.AppendLine(e.Data); };
            p.OutputDataReceived += add;
            p.ErrorDataReceived += add;
            p.Start();
            if (pin && pinned >= 0)
            {
                try { p.ProcessorAffinity = (IntPtr)(1L << pinned); p.PriorityClass = ProcessPriorityClass.High; }
                catch (Exception) { } // already exited, or refused: timings are just noisier
            }
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            p.WaitForExit();
            var o = output.ToString().Trim();
            if (p.ExitCode != 0)
                throw new Exception(string.Format("{0} exit 0x{1:x}: {2}", program, p.ExitCode, o.Substring(Math.Max(0, o.Length - 300))));
            return o;
        }
    }

    static double Ms(string res) { return double.Parse(Regex.Match(res, "([0-9.]+) ms").Groups[1].Value, Inv); }

    void Best(Dictionary<string, double> d, string name, double v) { if (!d.ContainsKey(name) || v < d[name]) d[name] = v; }

    static string CpuName()
    {
        try
        {
            var v = Microsoft.Win32.Registry.GetValue(@"HKEY_LOCAL_MACHINE\HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString", null);
            if (v != null) return v.ToString().Trim();
        }
        catch (Exception) { }
        return "unknown CPU";
    }

    void Bench(int rate, string mode, string app)
    {
        foreach (var f in Directory.GetFiles(work).Where(f => !f.EndsWith("in.flac"))) File.Delete(f);
        Say("{0}, {1} logical CPUs, {2}", CpuName(), Environment.ProcessorCount,
            pinned >= 0 ? "timed on CPU " + pinned + " at high priority" : "NOT pinned");
        Say("Converting FLAC to 48 kHz stereo float...");
        Run("ffmpeg", "-y -v error -i in.flac -ac 2 -ar 48000 -f f32le in.f32", false);
        double seconds = new FileInfo(In("in.f32")).Length / (48000.0 * 8);
        Say("{0:0.0} s of audio, {1} kb/s, {2}, {3}, complexity 10, 20 ms", seconds, rate / 1000, mode.ToUpper(), app);
        AddPlayer("original", "in.f32");
        FlacDecode(seconds);

        var r = rate.ToString(Inv);
        // the decoders' input: what libopus as usually built (SIMD) produces
        Run("enc_opus_simd", "in.f32 2 " + r + " 10 " + app + " " + mode + " 1 ref.pkts", false);

        // Interleaved: one pass of every codec per round, so heat and order affect all alike.
        Say("\r\nENCODE (best of {0} rounds, interleaved)", Reps);
        var names = new[] { "opus_c", "opus_simd", "oxopus", "oxopus_fast", "opus1" };
        var best = new Dictionary<string, double>();
        var size = new Dictionary<string, string>();
        for (int round = 1; round <= Reps; round++)
        {
            Say("round {0}/{1} ...", round, Reps);
            foreach (var name in names)
            {
                try
                {
                    var tail = " " + r + " 10 " + app + " " + mode + " 1 " + name + ".pkts";
                    string res;
                    if (name == "opus1") res = Run("cmp_opus1", "enc opus1 in.f32 2 " + r + " 10 " + mode + " 1 opus1.pkts", true, "OPUS_APP", app);
                    else if (name == "oxopus_fast") res = Run("enc_oxopus", "in.f32 2" + tail, true, "OXOPUS_FAST", "1");
                    else res = Run("enc_" + name, "in.f32 2" + tail);
                    Best(best, name, Ms(res));
                    size[name] = res.Substring(res.LastIndexOf("x ") + 2);
                }
                catch (Exception e) { Say(name + ": " + e.Message); }
            }
            Thread.Sleep(PauseMs);
        }
        foreach (var name in names.Where(best.ContainsKey))
        {
            Say("{0,-12} {1,9:0.0} ms {2,6:0}x  {3}", name, best[name], seconds * 1000 / best[name], size[name]);
            try
            {
                Run("refdec", name + ".pkts " + name + ".f32", false);
                AddPlayer(name, name + ".f32");
            }
            catch (Exception e) { Say(name + " decode-for-playback: " + e.Message); }
        }

        Say("\r\nDECODE (same libopus packets, best of {0} rounds, interleaved)", Reps);
        var decoders = new[] { "opus_c", "opus_simd", "oxopus", "oxopus_fast", "opus1", "ffmpeg" };
        var dec = new Dictionary<string, double>();
        var dead = new HashSet<string>();
        for (int round = 1; round <= Reps; round++)
        {
            foreach (var name in decoders.Where(n => !dead.Contains(n)))
            {
                try
                {
                    string res;
                    if (name == "opus1")
                    {
                        res = Run("cmp_opus1", "dec opus1 ref.pkts 1");
                        // the opus1 harness counts refused packets instead of failing
                        if (!res.EndsWith("errs=0")) throw new Exception(res);
                    }
                    else if (name == "oxopus_fast") res = Run("dec_oxopus", "ref.pkts 1", true, "OXOPUS_FAST", "1");
                    else res = Run("dec_" + name, "ref.pkts 1");
                    Best(dec, name, Ms(res));
                }
                catch (Exception e) { dead.Add(name); Say(name + ": " + e.Message); }
            }
            Thread.Sleep(PauseMs);
        }
        foreach (var name in decoders.Where(dec.ContainsKey))
            Say("{0,-12} {1,9:0.0} ms {2,6:0}x", name, dec[name], seconds * 1000 / dec[name]);

        Say("");
        Same("oxopus", "opus_c");
        Same("oxopus_fast", "opus_simd");
        Same("opus1", "opus_c");
        Same("opus1", "opus_simd");
        Say("libopus modes chosen: " + Modes("ref.pkts"));

        Say("\r\nFFMPEG ENCODE (experimental encoder, 1 run, may be slow)");
        try
        {
            var res = Run("enc_ffmpeg", "in.f32 2 " + r + " 1 ffmpeg.pkts");
            Say("{0,-12} {1}", "ffmpeg", res.Split(new[] { '\n' }).Last(l => l.Contains(" ms ")).Trim());
            Run("refdec", "ffmpeg.pkts ffmpeg.f32", false);
            AddPlayer("ffmpeg", "ffmpeg.f32");
        }
        catch (Exception e) { Say("ffmpeg: " + e.Message); }
        Say("\r\nDone. Close other programs and run twice to see how much the timings move.");
    }

    // oxopus's own FLAC decoder against libFLAC: whole file from memory, one core, MD5 check off.
    void FlacDecode(double seconds)
    {
        Say("\r\nFLAC DECODE (your file, best of {0} rounds, interleaved)", Reps);
        var names = new[] { "libflac", "oxopus" };
        var best = new Dictionary<string, double>();
        var samples = new Dictionary<string, string>();
        for (int round = 1; round <= Reps; round++)
        {
            foreach (var name in names)
            {
                try
                {
                    var res = Run("dec_flac_" + name, "in.flac 1");
                    Best(best, name, Ms(res));
                    samples[name] = res.Substring(res.IndexOf(" ms  ") + 5);
                }
                catch (Exception e) { Say(name + ": " + e.Message); }
            }
        }
        foreach (var name in names.Where(best.ContainsKey))
            Say("{0,-12} {1,9:0.0} ms {2,6:0}x", name, best[name], seconds * 1000 / best[name]);
        if (samples.Count == 2) Say("oxopus = libflac samples: {0}", samples["oxopus"] == samples["libflac"]);
    }

    void Same(string a, string b)
    {
        var x = In(a + ".pkts");
        var y = In(b + ".pkts");
        if (File.Exists(x) && File.Exists(y))
            Say("{0} = {1} packets: {2}", a, b, File.ReadAllBytes(x).SequenceEqual(File.ReadAllBytes(y)));
    }

    // Share of packets per coding mode, from the config number in each packet's first byte.
    string Modes(string file)
    {
        var b = File.ReadAllBytes(In(file));
        var count = new int[3];
        for (int i = 0; i + 4 < b.Length; i += 4 + BitConverter.ToInt32(b, i))
        {
            int config = b[i + 4] >> 3;
            count[config < 12 ? 0 : config < 16 ? 1 : 2]++;
        }
        double total = Math.Max(count.Sum(), 1);
        return string.Format(Inv, "SILK {0:0}%, hybrid {1:0}%, CELT {2:0}%", 100 * count[0] / total, 100 * count[1] / total, 100 * count[2] / total);
    }

    // Playback: switching version resumes at the same place (codec delay is not compensated).
    SoundPlayer player;
    readonly Stopwatch clock = new Stopwatch();
    double position; // seconds

    void AddPlayer(string label, string file)
    {
        Ui(() =>
        {
            if (players.Controls.Count == 0)
            {
                var stop = new Button { Text = "Stop", AutoSize = true };
                stop.Click += (s, e) => { StopAudio(); position = 0; };
                players.Controls.Add(stop);
            }
            var b = new Button { Text = "Play " + label, AutoSize = true };
            b.Click += (s, e) => Play(In(file));
            players.Controls.Add(b);
        });
    }

    void StopAudio()
    {
        if (player == null) return;
        position += clock.Elapsed.TotalSeconds;
        player.Stop();
        player.Dispose();
        player = null;
    }

    // f32 stereo 48 kHz file, from `position` on, as a 16-bit WAV in memory
    void Play(string file)
    {
        StopAudio();
        try
        {
            var wav = new MemoryStream();
            using (var f = File.OpenRead(file))
            {
                long start = (long)(position * 48000) * 8;
                if (start >= f.Length) { start = 0; position = 0; }
                f.Position = start;
                int bytes = (int)((f.Length - start) / 8) * 4;
                var w = new BinaryWriter(wav);
                w.Write(Encoding.ASCII.GetBytes("RIFF")); w.Write(36 + bytes); w.Write(Encoding.ASCII.GetBytes("WAVEfmt "));
                w.Write(16); w.Write((short)1); w.Write((short)2); w.Write(48000); w.Write(192000); w.Write((short)4); w.Write((short)16);
                w.Write(Encoding.ASCII.GetBytes("data")); w.Write(bytes);
                var buf = new byte[8 * 4800];
                int n;
                while ((n = f.Read(buf, 0, buf.Length)) >= 4)
                    for (int i = 0; i + 4 <= n; i += 4)
                        w.Write((short)Math.Max(-32768, Math.Min(32767, Math.Round(BitConverter.ToSingle(buf, i) * 32768.0))));
                w.Flush();
            }
            wav.Position = 0;
            player = new SoundPlayer(wav);
            player.Load();
            player.Play();
            clock.Restart();
        }
        catch (Exception e) { Say("playback: " + e.Message); }
    }

    [STAThread]
    static void Main(string[] a)
    {
        Application.EnableVisualStyles();
        var w = new OpusBench();
        if (a.Length >= 3 && a[0] == "--run")
        {
            w.autoLog = Path.GetFullPath(a[2]);
            var input = Path.GetFullPath(a[1]);
            if (a.Length > 3) w.bitrate.Value = int.Parse(a[3], Inv);
            if (a.Length > 4) w.rateMode.SelectedIndex = Array.IndexOf(new[] { "cbr", "vbr", "cvbr" }, a[4]);
            if (a.Length > 5) w.application.SelectedIndex = a[5] == "rld" ? 1 : 0;
            w.Shown += (s, e) => w.Start(input);
        }
        Application.Run(w);
    }
}
