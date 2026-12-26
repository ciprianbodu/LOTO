// Ambient playback lives in the header and survives NiceGUI panel refreshes.
(() => {
  if (customElements.get("loto-ambient")) return;
  const settingsKey = "loto.audio.v1";

  class LotoAmbient extends HTMLElement {
    constructor() {
      super();
      const root = this.attachShadow({mode: "open"});
      root.innerHTML = `
        <style>
          :host { position:relative;display:inline-flex;font:500 14px/1.45 system-ui,sans-serif;
            color:#e7f2ff;letter-spacing:normal;--mint:#83dfcf;--line:#354c65 }
          * { box-sizing:border-box }
          [hidden] { display:none!important }
          .controls { display:flex;border:1px solid var(--line);border-radius:11px;background:#17283c }
          button { color:inherit;background:transparent;border:0;border-radius:10px;font:inherit;
            cursor:pointer;display:flex;align-items:center;justify-content:center;gap:8px;
            padding:0 12px;min-height:36px;min-width:36px }
          button:hover { background:#243c54 }
          button:focus-visible,input:focus-visible { outline:2px solid #99ccff;outline-offset:3px }
          #toggle { border-radius:10px 0 0 10px }
          #toggle[aria-pressed=true] { color:var(--mint);background:#143c41 }
          #toggle[aria-busy=true] { color:#bcd8fb }
          #menu { border-radius:0 10px 10px 0;border-left:1px solid var(--line);padding:0 8px }
          #menu[aria-expanded=true] svg { transform:rotate(180deg) }
          svg { fill:none;stroke:currentColor;stroke-width:1.9;stroke-linecap:round;stroke-linejoin:round }
          #panel { position:absolute;right:0;top:calc(100% + 10px);width:min(282px, 100vw - 32px);
            padding:16px;border:1px solid var(--line);background:#152438;
            box-shadow:0 14px 36px #0006;border-radius:14px;z-index:3 }
          .line { display:flex;align-items:center;justify-content:space-between;gap:10px }
          output { color:var(--mint);font-variant-numeric:tabular-nums }
          input { margin:0;cursor:pointer;accent-color:var(--mint) }
          input[type=range] { width:100%;height:34px }
          input[type=checkbox] { width:18px;height:18px }
          .alert { font-size:13px;border-top:1px solid var(--line);padding-top:12px;cursor:pointer }
          #status { font-size:12px;color:#bed1e6;margin:0 0 12px }
          @media(max-width:720px) { #toggle span { display:none } #toggle { padding:0 9px } }
          @media(pointer:coarse) { button { min-width:40px;min-height:40px } }
        </style>
        <div class="controls">
          <button type="button" id="toggle" aria-label="Sunet ambiental" aria-pressed="false">
            <svg width="20" height="20" viewBox="0 0 24 24" aria-hidden="true">
              <path d="M3 10v4m4-8v12m5-15v18m5-14v10m4-7v4"/>
            </svg><span>Ambient</span>
          </button>
          <button type="button" id="menu" aria-label="Setări audio" title="Setări audio" aria-expanded="false" aria-controls="panel">
            <svg width="16" height="16" viewBox="0 0 24 24" aria-hidden="true"><path d="m6 9 6 6 6-6"/></svg>
          </button>
        </div>
        <section id="panel" aria-label="Setări audio" hidden>
          <label class="line" for="volume">Volum ambiental <output for="volume"></output></label>
          <input id="volume" type="range" min="0" max="100" step="1" aria-label="Volum ambiental">
          <p id="status" role="status"></p>
          <label class="line alert">Semnal la finalul generării<input id="alert" type="checkbox"></label>
        </section>`;
      this.toggle = root.querySelector("#toggle");
      this.menu = root.querySelector("#menu");
      this.panel = root.querySelector("#panel");
      this.volume = root.querySelector("#volume");
      this.alert = root.querySelector("#alert");
      this.status = root.querySelector("#status");
      this.toggle.onclick = () => {
        this.enabled = !this.enabled;
        if (this.enabled && !this.volume.valueAsNumber) this.volume.value = 25;
        this.save();
        this.update(true);
      };
      this.volume.oninput = () => {
        this.save();
        this.render();
        if (this.enabled && !this.source) this.update(true);
        else this.fade();
      };
      this.alert.onchange = () => this.save();
      this.menu.onclick = () => this.showSettings(this.panel.hidden);
    }

    connectedCallback() {
      this.listeners = new AbortController();
      const options = {signal: this.listeners.signal};
      this.restore();
      document.addEventListener("pointerdown", e => {
        if (!e.composedPath().includes(this)) this.showSettings(false);
      }, options);
      document.addEventListener("focusin", e => {
        if (e.target !== this) this.showSettings(false);
      }, options);
      this.addEventListener("keydown", e => {
        if (e.key === "Escape" && !this.panel.hidden) {
          this.showSettings(false);
          this.menu.focus();
        }
      }, options);
      document.addEventListener("loto:completed", () => this.notify(), options);
      document.addEventListener("visibilitychange", () => this.update(), options);
      window.addEventListener("pagehide", () => this.release(), options);
      window.addEventListener("pageshow", e => { if (e.persisted) this.restore(); }, options);
      window.addEventListener("storage", e => {
        if (e.key === settingsKey) this.restore();
      }, options);
      // Browsers require a user gesture for the first AudioContext on a new page.
      const unlock = e => {
        if (e.isTrusted && this.enabled && !this.context && !e.composedPath().includes(this.toggle)) {
          this.update(true);
        }
      };
      document.addEventListener("click", unlock, {capture:true, ...options});
      document.addEventListener("keydown", unlock, {capture:true, ...options});
    }

    disconnectedCallback() {
      this.listeners.abort();
      this.release();
    }

    showSettings(open) {
      this.panel.hidden = !open;
      this.menu.setAttribute("aria-expanded", String(open));
    }

    restore() {
      let prefs;
      try { prefs = JSON.parse(localStorage.getItem(settingsKey)); } catch {}
      this.volume.value = Number.isFinite(prefs?.volume) ? prefs.volume : 25;
      this.alert.checked = prefs?.alert !== false;
      this.enabled = prefs?.enabled === true;
      this.update();
    }

    save() {
      try {
        localStorage.setItem(settingsKey, JSON.stringify({
          enabled: this.enabled, volume: this.volume.valueAsNumber, alert: this.alert.checked,
        }));
      } catch {} // Playback also works when storage is disabled.
    }

    render(message) {
      const level = this.volume.valueAsNumber;
      const text = message || (!this.enabled ? "Oprit" : !level ? "Volum zero" :
        document.hidden ? "În pauză" : !this.context ? "Pornește la prima interacțiune" :
        !this.source ? "Se încarcă…" : "În redare");
      this.status.textContent = text;
      this.shadowRoot.querySelector("output").value = level + "%";
      this.toggle.setAttribute("aria-pressed", String(this.enabled));
      this.toggle.setAttribute("aria-busy", String(Boolean(this.loading && this.enabled)));
      this.toggle.title = (this.enabled ? "Oprește" : "Pornește") + " sunetul ambiental · " + text;
    }

    audioContext() {
      if (!this.context) {
        this.context = new (window.AudioContext || window.webkitAudioContext)();
      }
      return this.context;
    }

    fade() {
      if (!this.gain) return;
      const on = this.enabled && !document.hidden;
      this.gain.gain.setTargetAtTime(on ? this.volume.valueAsNumber / 100 : 0,
                                    this.context.currentTime, on ? 0.09 : 0.035);
    }

    async update(gesture = false) {
      this.render();
      clearTimeout(this.pauseTimer);
      if (!this.enabled || document.hidden) {
        this.fade();
        this.pauseTimer = setTimeout(() => this.context?.suspend().catch(() => {}), 210);
        return;
      }
      if (!gesture && !this.context && !navigator.userActivation?.hasBeenActive) return;
      let ctx;
      try {
        ctx = this.audioContext();
        await ctx.resume();
        if (ctx !== this.context || !this.enabled || document.hidden) return;
        if (!this.source && !this.loading) {
          this.loading = true;
          this.render();
          try {
            const response = await fetch("/loto-audio/ambient.mp3", {signal:this.listeners.signal});
            if (!response.ok) throw new Error("Audio unavailable");
            const buffer = await ctx.decodeAudioData(await response.arrayBuffer());
            if (ctx !== this.context) return;
            this.gain = ctx.createGain();
            this.gain.gain.value = 0;
            this.gain.connect(ctx.destination);
            this.source = ctx.createBufferSource();
            this.source.buffer = buffer;
            // One extra second on either side keeps codec padding outside the loop.
            this.source.loop = true;
            this.source.loopStart = 1;
            this.source.loopEnd = 65;
            this.source.connect(this.gain);
            this.source.start(0, 1);
          } finally {
            if (ctx === this.context) this.loading = false;
          }
        }
        this.fade();
        this.render();
      } catch {
        if (!this.isConnected || !this.enabled || (ctx && ctx !== this.context)) return;
        this.release();
        this.enabled = false;
        this.save();
        this.render("Sunet indisponibil. Încearcă din nou.");
        this.showSettings(true);
      }
    }

    async notify() {
      if (!this.alert.checked || document.hidden) return;
      try {
        const ctx = this.audioContext();
        await ctx.resume();
        if (ctx !== this.context || !this.alert.checked || document.hidden) return;
        const tone = ctx.createOscillator(), envelope = ctx.createGain(), now = ctx.currentTime;
        tone.frequency.value = 880;
        envelope.gain.setValueAtTime(0, now);
        envelope.gain.linearRampToValueAtTime(0.055, now + 0.015);
        envelope.gain.exponentialRampToValueAtTime(0.0001, now + 0.35);
        tone.connect(envelope).connect(ctx.destination);
        tone.onended = () => {
          tone.disconnect();
          envelope.disconnect();
          if (!this.enabled && ctx === this.context) ctx.suspend().catch(() => {});
        };
        tone.start(now);
        tone.stop(now + 0.36);
      } catch {} // No audio device must not interrupt a generation.
    }

    release() {
      clearTimeout(this.pauseTimer);
      this.context?.close().catch(() => {});
      this.context = this.gain = this.source = null;
      this.loading = false;
    }
  }

  customElements.define("loto-ambient", LotoAmbient);
})();
