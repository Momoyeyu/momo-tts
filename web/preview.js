// The only media returned by the server is a new audition. Audio and derived
// waveform live in this tab and are discarded on disconnect or engine change.
const transport = document.getElementById("transport");
const play = document.getElementById("play");
const seek = document.getElementById("seek");
const download = document.getElementById("download");
const wave = document.getElementById("wave");
const pen = wave.getContext("2d");
const audio = new Audio();
let bars = [];

function clock(value) {
  return Math.floor(value / 60) + ":" + String(Math.floor(value % 60)).padStart(2, "0");
}

function paint() {
  const length = Number.isFinite(audio.duration) ? audio.duration : 0;
  const current = audio.currentTime;
  seek.max = String(length);
  seek.value = String(current);
  seek.setAttribute("aria-valuetext", clock(current) + " / " + clock(length));
  document.getElementById("duration").value = clock(length);
  if (!pen) return;
  const style = getComputedStyle(wave);
  const active = style.getPropertyValue("--momo-accent");
  const idle = style.getPropertyValue("--momo-muted");
  pen.clearRect(0, 0, wave.width, wave.height);
  bars.forEach((value, index) => {
    pen.fillStyle = index / bars.length <= current / length ? active : idle;
    const height = 3 + Math.round(value * 94);
    pen.fillRect(index * 8 + 2, 54 - height / 2, 5, height);
  });
}

for (const event of ["timeupdate", "loadedmetadata", "seeked"]) audio.addEventListener(event, paint);
for (const event of ["play", "pause"]) audio.addEventListener(event, () => {
  play.setAttribute("aria-label", audio.paused ? "播放" : "暂停");
  play.querySelector("use").setAttribute("href", audio.paused ? "#play-icon" : "#pause-icon");
});
seek.addEventListener("input", () => { audio.currentTime = Number(seek.value); });
play.addEventListener("click", async () => {
  if (!audio.paused) return audio.pause();
  try { await audio.play(); }
  catch { document.getElementById("action-error").textContent = "无法播放，请保存试听文件后检查音频设备。"; }
});

export function clearPreview() {
  transport.hidden = download.hidden = true;
  audio.pause();
  if (audio.hasAttribute("src")) {
    URL.revokeObjectURL(audio.src);
    audio.removeAttribute("src");
    audio.load();
  }
  bars = [];
  download.removeAttribute("href");
}

export async function showPreview(blob, engine, valid) {
  const ctx = new OfflineAudioContext(1, 1, 24000);
  const pcm = (await ctx.decodeAudioData(await blob.arrayBuffer())).getChannelData(0);
  if (!valid()) return;
  clearPreview();
  const peaks = new Array(120).fill(0);
  for (let i = 0; i < pcm.length; i++) {
    const index = Math.floor(i * peaks.length / pcm.length);
    peaks[index] = Math.max(peaks[index], Math.abs(pcm[i]));
  }
  const peak = Math.max(...peaks, .001);
  bars = peaks.map(value => Math.sqrt(value / peak));
  audio.src = URL.createObjectURL(blob);
  download.href = audio.src;
  download.download = "momo-" + engine + ".wav";
  transport.hidden = download.hidden = false;
  paint();
  play.focus();
}
