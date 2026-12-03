// AI Interview Coach front end
(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const state = { stream: null, recorder: null, chunks: [], videoBlob: null, fileName: null,
    liveTimer: null, clockTimer: null, startedAt: 0, history: [] };

  // ---------------------------------------------------------------- Theme
  const root = document.documentElement;
  try { const t = localStorage.getItem("theme"); if (t) root.dataset.theme = t; } catch (_) {}
  $("themeToggle").onclick = () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("theme", root.dataset.theme); } catch (_) {}
  };

  // ---------------------------------------------------------------- Question
  $("generateBtn").onclick = async () => {
    const btn = $("generateBtn");
    btn.disabled = true; btn.textContent = "Generating…";
    try {
      const r = await fetch("/api/generate-question", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role: $("role").value, difficulty: $("difficulty").value }),
      });
      const data = await r.json();
      if (data.success) $("question").value = data.question;
    } catch (e) {
      setStatus("Could not generate a question. Check that the server is running.");
    } finally {
      btn.disabled = false; btn.textContent = "✨ Generate New Question";
    }
  };

  // ---------------------------------------------------------------- Mode tabs
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.onclick = () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
      const record = tab.dataset.mode === "record";
      $("recordPanel").classList.toggle("hidden", !record);
      $("uploadPanel").classList.toggle("hidden", record);
      if (!record) stopCamera();
    };
  });

  // ---------------------------------------------------------------- Upload
  const setVideo = (blob, name) => {
    state.videoBlob = blob; state.fileName = name;
    const preview = $("preview");
    preview.src = URL.createObjectURL(blob);
    preview.classList.remove("hidden");
    $("analyzeBtn").disabled = false;
    setStatus(`Ready to analyse: ${name}`);
  };
  $("fileInput").onchange = (e) => {
    const f = e.target.files[0];
    if (!f) return;
    if (f.size > 100 * 1024 * 1024) return setStatus("That file is larger than 100 MB.");
    setVideo(f, f.name);
  };
  const drop = $("dropZone");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files[0];
    if (f) setVideo(f, f.name);
  });

  // ---------------------------------------------------------------- Camera + recording
  $("cameraBtn").onclick = async () => {
    if (state.stream) return stopCamera();
    try {
      state.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 1280, height: 720 }, audio: true });
      $("camera").srcObject = state.stream;
      $("cameraBtn").textContent = "Turn off camera";
      $("recordBtn").disabled = false;
      $("liveOverlay").classList.remove("hidden");
      startLiveFeedback();
    } catch (e) {
      setStatus("Camera or microphone permission was denied.");
    }
  };

  function stopCamera() {
    if (state.recorder && state.recorder.state === "recording") state.recorder.stop();
    if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
    clearInterval(state.liveTimer);
    $("cameraBtn").textContent = "Turn on camera";
    $("recordBtn").disabled = true;
    $("liveOverlay").classList.add("hidden");
    $("warnings").innerHTML = "";
  }

  $("recordBtn").onclick = () => {
    if (state.recorder && state.recorder.state === "recording") {
      state.recorder.stop();
      return;
    }
    const mime = ["video/webm;codecs=vp9,opus", "video/webm;codecs=vp8,opus", "video/webm", "video/mp4"]
      .find((m) => window.MediaRecorder && MediaRecorder.isTypeSupported(m));
    state.chunks = [];
    state.recorder = new MediaRecorder(state.stream, mime ? { mimeType: mime } : undefined);
    state.recorder.ondataavailable = (e) => e.data.size && state.chunks.push(e.data);
    state.recorder.onstop = () => {
      clearInterval(state.clockTimer);
      $("recBadge").classList.add("hidden");
      $("recordBtn").textContent = "● Start Recording";
      const type = state.recorder.mimeType || "video/webm";
      const ext = type.includes("mp4") ? "mp4" : "webm";
      setVideo(new Blob(state.chunks, { type }), `recording.${ext}`);
    };
    state.recorder.start(1000);
    state.startedAt = Date.now();
    $("recBadge").classList.remove("hidden");
    $("recordBtn").textContent = "⬛ Stop Recording";
    state.clockTimer = setInterval(() => {
      const s = Math.floor((Date.now() - state.startedAt) / 1000);
      $("recTime").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
      if (s >= 120) state.recorder.stop(); // server analyses at most 2 minutes
    }, 500);
  };

  // ---------------------------------------------------------------- Live feedback
  function startLiveFeedback() {
    const canvas = document.createElement("canvas");
    const video = $("camera");
    state.history = [];
    state.liveTimer = setInterval(async () => {
      if (!video.videoWidth) return;
      canvas.width = 480;
      canvas.height = Math.round(480 * video.videoHeight / video.videoWidth);
      canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
      try {
        const r = await fetch("/api/analyze-live-frame", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ frame: canvas.toDataURL("image/jpeg", 0.7) }),
        });
        const data = await r.json();
        if (data.success) showLive(data.feedback);
      } catch (_) { /* skip this frame */ }
    }, 2000);
  }

  function showLive(fb) {
    // Smooth scores over the last 3 frames so the numbers do not jump around
    state.history.push(fb);
    if (state.history.length > 3) state.history.shift();
    const avg = (k) => Math.round(state.history.reduce((a, f) => a + f[k], 0) / state.history.length);
    $("mEye").textContent = fb.face_detected ? `${avg("eye_contact")}%` : "–";
    $("mPosture").textContent = fb.face_detected ? `${avg("posture")}%` : "–";
    $("mEngage").textContent = fb.face_detected ? `${avg("engagement")}%` : "–";
    $("mEmotion").textContent = fb.emotion;
    $("warnings").innerHTML = fb.warnings.slice(0, 3).map((w) => `<li>${esc(w)}</li>`).join("");
  }

  // ---------------------------------------------------------------- Analysis
  function setStatus(msg) { $("status").textContent = msg; }

  $("analyzeBtn").onclick = async () => {
    if (!state.videoBlob) return;
    const form = new FormData();
    form.append("video", state.videoBlob, state.fileName);
    form.append("question", $("question").value);
    form.append("role", $("role").value);
    $("analyzeBtn").disabled = true;
    setStatus("Analysing your answer… this usually takes 20–60 seconds.");
    try {
      const r = await fetch("/api/analyze", { method: "POST", body: form });
      const data = await r.json();
      if (!data.success) throw new Error(data.error || "Analysis failed");
      renderReport(data.result);
      stopCamera();
      $("practiceView").classList.add("hidden");
      $("reportView").classList.remove("hidden");
      window.scrollTo(0, 0);
      setStatus("");
    } catch (e) {
      setStatus(e.message);
    } finally {
      $("analyzeBtn").disabled = false;
    }
  };

  $("backBtn").onclick = () => {
    $("reportView").classList.add("hidden");
    $("practiceView").classList.remove("hidden");
  };

  // ---------------------------------------------------------------- Report rendering
  const band = (n) => (n >= 75 ? "good" : n >= 50 ? "mid" : "low");
  const scoreBox = (label, n) => (n === undefined || n === null ? "" :
    `<div class="score ${band(n)}"><b>${Math.round(n)}</b>${esc(label)}</div>`);

  function highlightFillers(text, fillers) {
    let html = esc(text);
    Object.keys(fillers || {}).sort((a, b) => b.length - a.length).forEach((f) => {
      html = html.replace(new RegExp(`\\b(${f.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})\\b`, "gi"),
        '<span class="filler">$1</span>');
    });
    return html;
  }

  function section(title, body) { return body ? `<section class="card"><h2>${title}</h2>${body}</section>` : ""; }

  function renderReport(res) {
    const a = res.audio_coach || {};
    const v = res.video_coach || {};
    const t = res.transcript_pack || {};
    const m = t.metrics || {};
    const measured = v.measured || {};

    let html = section("⭐ Overall", `<div class="scores">
      ${scoreBox("Overall", a.overall_score)}
      ${scoreBox("Content", a.content_score)}
      ${scoreBox("Delivery", a.delivery_score ?? t.delivery_score)}
      ${scoreBox("Body language", v.body_language_score)}
      ${scoreBox("Eye contact", measured.eye_contact)}
      ${scoreBox("Posture", measured.posture)}
    </div>${a.summary ? `<p>${esc(a.summary)}</p>` : ""}
    ${a.confidence_level ? `<p class="muted">Confidence level: <b>${esc(a.confidence_level)}</b></p>` : ""}
    ${a.available === false ? `<p class="muted">${esc(a.reason)}</p>` : ""}`);

    if (a.strengths?.length) {
      html += section("✅ Strengths", `<ul class="list">${a.strengths.map((s) =>
        `<li><b>${esc(s.point)}</b>${s.example ? ` — <i>${esc(s.example)}</i>` : ""}</li>`).join("")}</ul>`);
    }
    if (a.improvements?.length) {
      html += section("⚠️ Areas for improvement", `<ul class="list">${a.improvements.map((i) =>
        `<li><b>${esc(i.issue)}</b><br>Why it matters: ${esc(i.why_it_matters)}<br>Fix: ${esc(i.fix)}</li>`).join("")}</ul>`);
    }
    if (m.word_count !== undefined) {
      const fillers = Object.entries(m.fillers || {}).map(([w, n]) => `<span class="pill">${esc(w)} × ${n}</span>`).join("") || "None 🎉";
      html += section("🎤 Speech analysis", `
        <p>Pace: <b>${m.wpm} WPM</b> (${esc(m.pace_verdict)}; ideal ${m.ideal_wpm_range.join("–")})</p>
        <p>Words: ${m.word_count} · Filler rate: ${m.filler_rate_percent}% · Long pauses: ${m.long_pauses.length}</p>
        <p>Fillers: ${fillers}</p>
        <h3>Transcript</h3><div class="transcript">${highlightFillers(t.transcript, m.fillers)}</div>`);
    }
    const parts = ["eye_contact", "expression", "posture", "hands_and_shoulders", "environment"]
      .filter((k) => v[k]?.assessment)
      .map((k) => `<h3>${esc(k.replace(/_/g, " "))}</h3><p>${esc(v[k].assessment)}</p>
        ${v[k].steps?.length ? `<ul class="list">${v[k].steps.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>` : ""}`)
      .join("");
    html += section("📹 Body language", `${v.top_priority ? `<p><b>Top priority:</b> ${esc(v.top_priority)}</p>` : ""}
      ${measured.face_visible_percent !== undefined ? `<p class="muted">Face visible in ${measured.face_visible_percent}% of sampled frames · dominant expression: ${esc(measured.dominant_emotion || "n/a")}</p>` : ""}
      ${parts}
      ${measured.recurring_warnings?.length ? `<ul class="warnings">${measured.recurring_warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>` : ""}`);
    if (a.rewritten_answer) {
      html += section("💡 Stronger answer (STAR method)", `<p>${esc(a.rewritten_answer)}</p>`);
    }
    if (a.tips?.length) {
      html += section("📌 Actionable tips", `<ol class="list">${a.tips.map((tip) =>
        `<li><b>${esc(tip.tip)}</b><br>${esc(tip.how_to_practice)}</li>`).join("")}</ol>`);
    }
    $("report").innerHTML = html;
  }
})();
