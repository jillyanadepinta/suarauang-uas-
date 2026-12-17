from flask import Flask, request, jsonify, make_response
from ultralytics import YOLO
from PIL import Image, ImageOps

app = Flask(__name__)
model = YOLO("best.pt")

NOMINAL = {
    "1k": 1000,
    "2k": 2000,
    "5k": 5000,
    "10k": 10000,
    "20k": 20000,
    "50k": 50000,
    "100k": 100000,
}

CONF_MENTAH = 0.10  # log diagnostik di terminal
CONF_TAMPIL = 0.25  # kotak mulai tampil (kuning/oranye)
CONF_YAKIN = 0.75   # kotak hijau dan langsung dibacakan

def format_rp(angka: int) -> str:
    return f"Rp{angka:,}".replace(",", ".")

HTML = r"""
<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SuaraUang — Deteksi Nominal Rupiah</title>
  <style>
    :root {
      --bg: #0b1120;
      --card: #131c31;
      --border: #24324d;
      --text: #f8fafc;
      --muted: #94a3b8;
      --green: #00e676;
      --amber: #ffab00;
      --blue: #38bdf8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top, #172554 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
      padding: 16px;
    }
    .wrap { max-width: 720px; margin: 0 auto; }

    /* Layar pembuka aksesibel layar penuh */
    #mulai {
      position: fixed;
      inset: 0;
      width: 100%;
      z-index: 20;
      border: none;
      cursor: pointer;
      color: #fff;
      background: linear-gradient(160deg, #0f172a 0%, #1d4ed8 100%);
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      gap: 14px;
      padding: 24px;
      text-align: center;
    }
    #mulai[hidden] { display: none; }
    #mulai .logo-awal {
      width: 76px; height: 76px; border-radius: 20px;
      background: rgba(255,255,255,0.14);
      display: grid; place-items: center; font-size: 36px; font-weight: 800;
      border: 2px solid rgba(255,255,255,0.3);
    }
    #mulai .judul-awal { font-size: 34px; font-weight: 800; letter-spacing: -0.5px; }
    #mulai .sub-awal { font-size: 18px; color: #dbeafe; max-width: 420px; line-height: 1.5; }

    /* Header */
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }
    .brand { display: flex; align-items: center; gap: 10px; }
    .brand-icon {
      width: 38px; height: 38px; border-radius: 10px;
      background: linear-gradient(135deg, var(--green), var(--blue));
      color: #052e16; font-weight: 900; font-size: 16px;
      display: grid; place-items: center;
    }
    .brand h1 { margin: 0; font-size: 22px; letter-spacing: -0.3px; }
    .brand small { display: block; color: var(--muted); font-size: 12px; }

    .header-kanan { display: flex; align-items: center; gap: 8px; }
    .live-pill {
      display: inline-flex; align-items: center; gap: 6px;
      background: rgba(0, 230, 118, 0.12);
      border: 1px solid rgba(0, 230, 118, 0.35);
      color: var(--green);
      font-size: 12px; font-weight: 700;
      padding: 6px 10px; border-radius: 999px;
    }
    .dot {
      width: 8px; height: 8px; border-radius: 50%; background: var(--green);
      animation: kedip 1.2s infinite;
    }
    @keyframes kedip { 0%, 100% { opacity: 1; } 50% { opacity: 0.25; } }

    select {
      background: var(--card); color: var(--text);
      border: 1px solid var(--border); border-radius: 8px;
      padding: 7px 10px; font-size: 13px; max-width: 190px;
    }

    /* Kamera */
    #kamera {
      position: relative;
      background: #020617;
      border-radius: 16px;
      overflow: hidden;
      border: 1px solid var(--border);
      box-shadow: 0 20px 45px rgba(0, 0, 0, 0.45);
    }
    #video { width: 100%; display: block; }
    #overlay { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }

    /* Kartu hasil utama */
    .hasil-card {
      margin-top: 14px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 16px 18px;
      transition: border-color 0.25s, box-shadow 0.25s;
    }
    .hasil-card.aktif {
      border-color: var(--green);
      box-shadow: 0 0 0 3px rgba(0, 230, 118, 0.16);
    }
    .hasil-atas {
      display: flex; align-items: baseline; justify-content: space-between;
      gap: 12px; flex-wrap: wrap;
    }
    #nominal-besar {
      font-size: 34px; font-weight: 800; letter-spacing: -0.5px;
      color: var(--green);
    }
    .hasil-card:not(.aktif) #nominal-besar { color: var(--muted); font-size: 22px; font-weight: 700; }
    #pesan { margin: 4px 0 0; font-size: 16px; color: #e2e8f0; font-weight: 600; }
    #chips { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
    .chip {
      background: rgba(56, 189, 248, 0.12);
      border: 1px solid rgba(56, 189, 248, 0.3);
      color: #bae6fd;
      padding: 4px 10px; border-radius: 999px; font-size: 13px; font-weight: 600;
    }
    #info { margin: 10px 0 0; font-size: 12px; color: var(--muted); }

    /* Riwayat ringkas */
    .riwayat-card {
      margin-top: 12px;
      background: rgba(19, 28, 49, 0.65);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 12px 16px;
    }
    .riwayat-judul { font-size: 12px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); margin: 0 0 8px; }
    #riwayat-list { list-style: none; padding: 0; margin: 0; display: grid; gap: 6px; font-size: 13px; }
    #riwayat-list li {
      display: flex; justify-content: space-between; gap: 8px;
      padding: 6px 10px; border-radius: 8px; background: rgba(15, 23, 42, 0.7);
    }
    .waktu { color: var(--muted); font-variant-numeric: tabular-nums; }
  </style>
</head>
<body>
  <button id="mulai" autofocus>
    <div class="logo-awal">Rp</div>
    <div class="judul-awal">SuaraUang</div>
    <div class="sub-awal">Sentuh layar di mana saja untuk mengaktifkan kamera dan deteksi suara otomatis</div>
  </button>

  <div class="wrap">
    <header>
      <div class="brand">
        <div class="brand-icon">Rp</div>
        <div>
          <h1>SuaraUang</h1>
          <small>Deteksi Nominal Rupiah Real-Time</small>
        </div>
      </div>
      <div class="header-kanan">
        <span class="live-pill"><span class="dot"></span>LIVE</span>
        <select id="pilihKamera" aria-label="Pilih kamera"></select>
      </div>
    </header>

    <div id="kamera">
      <video id="video" autoplay playsinline muted></video>
      <canvas id="overlay"></canvas>
    </div>

    <section id="kartu-hasil" class="hasil-card">
      <div class="hasil-atas">
        <div id="nominal-besar">Siap Memindai</div>
      </div>
      <div id="pesan" aria-live="polite">Arahkan uang ke kamera</div>
      <div id="chips"></div>
      <p id="info">Menunggu kamera...</p>
    </section>

    <section class="riwayat-card">
      <p class="riwayat-judul">Riwayat Bacaan Terakhir</p>
      <ul id="riwayat-list">
        <li><span class="waktu">Belum ada deteksi yakin</span><span>—</span></li>
      </ul>
    </section>
  </div>

  <script>
    const $ = id => document.getElementById(id);
    const BATAS_YAKIN = 0.75;
    const NAMA_RP = {
      "1k": "Rp1.000", "2k": "Rp2.000", "5k": "Rp5.000",
      "10k": "Rp10.000", "20k": "Rp20.000", "50k": "Rp50.000", "100k": "Rp100.000"
    };

    let terakhir = "", kosong = 0;
    let streamAktif = null, berjalan = false;
    let audioCtx = null;
    const riwayat = [];

    function nadaKonfirmasi() {
      try {
        if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        const now = audioCtx.currentTime;
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(880, now);
        osc.frequency.setValueAtTime(1174, now + 0.07);
        gain.gain.setValueAtTime(0.08, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.18);
        osc.connect(gain);
        gain.connect(audioCtx.destination);
        osc.start(now);
        osc.stop(now + 0.19);
      } catch (_) {}
    }

    function bicara(teks, denganNada = false) {
      if (denganNada) nadaKonfirmasi();
      if (!("speechSynthesis" in window)) return;
      const u = new SpeechSynthesisUtterance(teks);
      u.lang = "id-ID";
      speechSynthesis.cancel();
      setTimeout(() => speechSynthesis.speak(u), denganNada ? 120 : 0);
    }

    function tambahRiwayat(totalRp, jumlah) {
      const jam = new Date().toLocaleTimeString("id-ID", { hour: "2-digit", minute: "2-digit", second: "2-digit" });
      riwayat.unshift({ jam, totalRp, jumlah });
      if (riwayat.length > 4) riwayat.pop();
      $("riwayat-list").innerHTML = riwayat
        .map(r => `<li><span class="waktu">${r.jam} • ${r.jumlah} lembar</span><strong>${r.totalRp}</strong></li>`)
        .join("");
    }

    function gambarSudut(ctx, x, y, w, h, warna) {
      const s = Math.min(22, w * 0.22, h * 0.22);
      ctx.strokeStyle = warna;
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(x, y + s); ctx.lineTo(x, y); ctx.lineTo(x + s, y);
      ctx.moveTo(x + w - s, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + s);
      ctx.moveTo(x, y + h - s); ctx.lineTo(x, y + h); ctx.lineTo(x + s, y + h);
      ctx.moveTo(x + w - s, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - s);
      ctx.stroke();
    }

    function gambarKotak(kotak) {
      const cv = $("overlay"), v = $("video");
      if (!v.clientWidth || !v.clientHeight) return;
      cv.width = v.clientWidth;
      cv.height = v.clientHeight;
      const ctx = cv.getContext("2d");
      ctx.clearRect(0, 0, cv.width, cv.height);
      ctx.font = "bold 15px system-ui, sans-serif";
      ctx.textBaseline = "top";

      for (const k of kotak) {
        const x = k.x1 * cv.width, y = k.y1 * cv.height;
        const w = (k.x2 - k.x1) * cv.width, h = (k.y2 - k.y1) * cv.height;
        const yakin = k.conf >= BATAS_YAKIN;
        const warna = yakin ? "#00e676" : "#ffab00";

        ctx.fillStyle = yakin ? "rgba(0, 230, 118, 0.14)" : "rgba(255, 171, 0, 0.10)";
        ctx.fillRect(x, y, w, h);

        ctx.strokeStyle = yakin ? "rgba(0, 230, 118, 0.45)" : "rgba(255, 171, 0, 0.45)";
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, w, h);
        gambarSudut(ctx, x, y, w, h, warna);

        const nama = NAMA_RP[k.label] || k.label;
        const label = `${nama} • ${Math.round(k.conf * 100)}%`;
        const lebar = ctx.measureText(label).width + 16;
        const lx = Math.min(Math.max(0, x), Math.max(0, cv.width - lebar));
        const ly = Math.max(0, y - 30);

        ctx.fillStyle = warna;
        ctx.fillRect(lx, ly, lebar, 26);
        ctx.fillStyle = "#052e16";
        ctx.fillText(label, lx + 8, ly + 5);
      }
    }

    async function muatKamera() {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cams = devices.filter(d => d.kind === "videoinput");
      const sel = $("pilihKamera");
      const prev = sel.value;
      sel.innerHTML = "";
      cams.forEach((c, i) => {
        const opt = document.createElement("option");
        opt.value = c.deviceId;
        opt.textContent = c.label || `Kamera ${i + 1}`;
        sel.appendChild(opt);
      });
      if (prev && cams.some(c => c.deviceId === prev)) sel.value = prev;
    }

    async function bukaKamera(deviceId) {
      if (streamAktif) streamAktif.getTracks().forEach(t => t.stop());
      const video = deviceId
        ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } };
      streamAktif = await navigator.mediaDevices.getUserMedia({ video, audio: false });
      $("video").srcObject = streamAktif;
      await muatKamera();
    }

    async function pindai() {
      if (!berjalan) return;
      const v = $("video");
      try {
        if (v.videoWidth && v.videoHeight) {
          const c = document.createElement("canvas");
          c.width = v.videoWidth;
          c.height = v.videoHeight;
          c.getContext("2d").drawImage(v, 0, 0);
          const foto = await new Promise(ok => c.toBlob(ok, "image/jpeg", 0.85));
          const data = new FormData();
          data.append("foto", foto, "foto.jpg");

          const ctrl = new AbortController();
          const timer = setTimeout(() => ctrl.abort(), 5000);
          const json = await (await fetch("/deteksi", { method: "POST", body: data, signal: ctrl.signal })).json();
          clearTimeout(timer);

          gambarKotak(json.kotak || []);
          $("info").textContent = `${json.debug} • Resolusi ${v.videoWidth}x${v.videoHeight}`;

          if (json.jumlah > 0) {
            kosong = 0;
            $("kartu-hasil").classList.add("aktif");
            $("nominal-besar").textContent = json.total_rp;
            $("chips").innerHTML = (json.rincian || [])
              .map(item => `<span class="chip">${item}</span>`)
              .join("");

            if (json.pesan !== terakhir) {
              terakhir = json.pesan;
              $("pesan").textContent = json.pesan;
              tambahRiwayat(json.total_rp, json.jumlah);
              bicara(json.pesan, true);
            }
          } else {
            if (++kosong >= 2) {
              terakhir = "";
              $("kartu-hasil").classList.remove("aktif");
              $("chips").innerHTML = "";
              if (json.kotak && json.kotak.length) {
                $("nominal-besar").textContent = "Mencari Fokus...";
                $("pesan").textContent = "Dekatkan uang dan tahan sebentar";
              } else {
                $("nominal-besar").textContent = "Siap Memindai";
                $("pesan").textContent = "Arahkan uang ke kamera";
              }
            }
          }
        }
      } catch (e) {
        $("kartu-hasil").classList.remove("aktif");
        $("nominal-besar").textContent = "Koneksi Terputus";
        $("pesan").textContent = "Koneksi bermasalah";
        $("info").textContent = e.message || "Gagal memanggil server";
      }
      setTimeout(pindai, 600);
    }

    $("mulai").onclick = async () => {
      $("mulai").hidden = true;
      bicara("Kamera aktif. Arahkan uang ke kamera");
      try {
        await bukaKamera("");
        berjalan = true;
        pindai();
      } catch (e) {
        bicara("Kamera tidak bisa dibuka, periksa izin kamera");
        $("mulai").hidden = false;
      }
    };

    $("pilihKamera").onchange = e => bukaKamera(e.target.value);
  </script>
</body>
</html>
"""

@app.route("/")
def index():
    resp = make_response(HTML)
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp

@app.route("/deteksi", methods=["POST"])
def deteksi():
    try:
        foto = Image.open(request.files["foto"].stream)
        foto = ImageOps.exif_transpose(foto).convert("RGB")
    except (KeyError, OSError):
        return jsonify(jumlah=0, kotak=[], pesan="File bukan gambar yang valid", debug="Input invalid")

    hasil = model(foto, conf=CONF_MENTAH, agnostic_nms=True, verbose=False)[0]
    kotak, yakin, mentah, rincian = [], [], [], []

    for xyxyn, conf, cls in zip(
        hasil.boxes.xyxyn.tolist(),
        hasil.boxes.conf.tolist(),
        hasil.boxes.cls.tolist(),
    ):
        label = model.names[int(cls)]
        nominal = NOMINAL.get(label)
        if nominal is None:
            continue
        mentah.append((label, round(conf * 100)))
        if conf >= CONF_TAMPIL:
            kotak.append(dict(x1=xyxyn[0], y1=xyxyn[1], x2=xyxyn[2], y2=xyxyn[3], label=label, conf=conf))
        if conf >= CONF_YAKIN:
            yakin.append(nominal)
            rincian.append(f"{format_rp(nominal)} ({round(conf * 100)}%)")

    debug = f"Mentah tertinggi: {mentah[0][0]} ({mentah[0][1]}%)" if mentah else "Belum ada deteksi >= 10%"
    print(f"[DETEKSI {foto.size[0]}x{foto.size[1]}] {mentah}", flush=True)

    if not yakin:
        return jsonify(jumlah=0, kotak=kotak, total_rp="", rincian=[], pesan="Uang tidak terdeteksi", debug=debug)

    total = sum(yakin)
    pesan = f"Terdeteksi {len(yakin)} lembar, total {total} rupiah"
    return jsonify(
        jumlah=len(yakin),
        kotak=kotak,
        total_rp=format_rp(total),
        rincian=rincian,
        pesan=pesan,
        debug=debug,
    )

if __name__ == "__main__":
    print("=== SuaraUang berjalan di http://127.0.0.1:5000 ===", flush=True)
    app.run(host="127.0.0.1", port=5000, debug=False)