# app.py
# ==========================================
# STREAMLIT: AMOLED UI + LOGIN/REGISTER
# + ENTER-TO-SEND CHAT (streaming) + SMART DATA ASSISTANT + PREDIKSI
# + AMOLED RAINBOW (animated) chat bg
# + 3D MODEL: Multi-Viewer (Local/Folder, Upload, Sketchfab)
# + Kamera deteksi mobil (Gemini Vision opsional)
# ==========================================
import os, time, hashlib, sqlite3, difflib, base64, pathlib, glob, json
from typing import Dict, Any, Tuple, Generator, Optional, List

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.linear_model import LinearRegression

# ====== Optional LLM (Gemini) ======
GEMINI_ENV = os.environ.get("GEMINI_API_KEY", "AIzaSyDhcfAt0nJzyTkuLe12y5YrjrQpbCMMc_E")
try:
    import google.generativeai as genai
    HAVE_GENAI = True
except Exception:
    HAVE_GENAI = False

# ====== Config ======
MAX_INLINE_BYTES = 12_000_000  # ~12MB untuk inline data URL (agar cepat)
DEFAULT_GLB_PRIMARY = "2023_lotus_emira_turbo_se_compressed.glb"
DEFAULT_GLB_FALLBACK = "2023_lotus_emira_turbo_se.glb"

# =========== PAGE CONFIG ===========
st.set_page_config(page_title="🚘 Prediksi + Chat AI", page_icon="🚗", layout="wide")

# =========== AMOLED CSS + Anti-dim ===========
st.markdown("""
<style>
:root{ --bg:#000; --card:#0a0a0a; --card-2:#0e0e0e; --text:#e5e7eb; --muted:#9ca3af; --ang:0deg; }
html, body, .stApp { background:var(--bg)!important; color:var(--text)!important;
  font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial; }
/* anti dim */
[data-testid="stStatusWidget"]{ visibility:hidden!important; opacity:0!important; height:0!important; width:0!important; }
.stSpinner, .stAlert:has(.stSpinner){ display:none!important; }

/* Auth card */
.auth-card{ width:360px; max-width:92vw; margin:7vh auto; background:linear-gradient(180deg,var(--card),var(--card-2));
  border:1px solid rgba(255,255,255,.04); border-radius:22px; padding:26px 24px 22px;
  box-shadow:0 20px 40px rgba(0,0,0,.55), inset 0 1px 0 rgba(255,255,255,.03); }
.auth-title{ text-align:center; font-weight:800; font-size:28px; color:#f3f4f6; margin-bottom:16px; }

/* Inputs */
.n-input label{ display:none!important; }
.input-wrap{ position:relative; margin-bottom:12px; }
.input-ico{ position:absolute; left:16px; top:50%; transform:translateY(-50%); color:#8b93a6; font-size:15px; }
.n-input .stTextInput > div > div > input, .n-input .stPassword  > div > div > input{
  height:48px!important; border:none!important; outline:none!important; padding-left:44px!important; border-radius:16px!important; color:#f3f4f6!important;
  background:linear-gradient(180deg,#0e0f12,#0a0a0a);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.05), inset 0 -1px 0 rgba(0,0,0,.7);
}
.n-input input::placeholder{ color:#7b8496!important; }
.n-input input:focus{ box-shadow:0 0 0 2px rgba(122,162,255,.25), inset 0 1px 0 rgba(255,255,255,.05), inset 0 -1px 0 rgba(0,0,0,.7)!important; }

/* Buttons */
.n-btn .stButton>button{ width:100%; height:48px; border:none; border-radius:16px; font-weight:800;
  color:#e5e7eb; background:linear-gradient(180deg,#1a2237,#111827);
  border:1px solid rgba(122,162,255,.28); box-shadow:0 8px 18px rgba(59,130,246,.2), inset 0 1px 0 rgba(255,255,255,.06);
}

/* Topbar */
.topbar{ position:sticky; top:0; z-index:10; backdrop-filter:blur(10px);
  background:rgba(0,0,0,.55); border-bottom:1px solid rgba(255,255,255,.06); padding:10px 8px; }
.brand{ font-weight:900; color:#e5e7eb; }
.kbd{ display:inline-block; padding:2px 6px; border-radius:6px; background:#0a0a0a; border:1px solid rgba(255,255,255,.08); font-size:12px; color:#cbd5e1; }

/* Chat area */
#chat-wrap{ position:relative; overflow:hidden; isolation:isolate; border-radius:16px; border:1px solid rgba(255,255,255,.06);
  width:min(1100px,96vw); min-height:62vh; margin:8px auto 0 auto; background:rgba(0,0,0,.45); }
#chat-wrap .chat-layer{ position:relative; z-index:1; padding:6px; }

/* AMOLED rainbow bg */
#chat-wrap::before, #chat-wrap::after{ content:""; position:absolute; inset:-4%; z-index:0; pointer-events:none; }
#chat-wrap::before{
  background: conic-gradient(from var(--ang), #ff0066, #ff7a00, #ffd400, #00ff85, #00d1ff, #7a5cff, #ff00cc, #ff0066);
  filter: blur(52px) saturate(1.15); opacity:.35; animation: spin 18s linear infinite;
}
#chat-wrap::after{
  background:
    radial-gradient(1000px 700px at 20% 10%, rgba(122,162,255,.35), transparent 60%),
    radial-gradient(900px 600px at 82% 78%, rgba(255,94,0,.30), transparent 60%),
    radial-gradient(800px 600px at 12% 88%, rgba(168,85,247,.26), transparent 58%);
  filter: blur(42px) saturate(1.1); mix-blend-mode: screen; opacity:.8; animation: drift 26s ease-in-out infinite alternate;
}
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes drift { 0% { transform: translate3d(0,0,0) } 50% { transform: translate3d(-2.4%, 1.6%, 0) } 100% { transform: translate3d(2.4%, -1.6%, 0) } }

/* Chat input */
[data-testid="stChatInput"] textarea{
  border-radius:12px!important; border:1px solid rgba(255,255,255,.08)!important; background:#0b0b0b!important; color:#f3f4f6!important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.04);
}
</style>
""", unsafe_allow_html=True)

# ========== Helpers 3D (scan folder / data URL) ==========
def _list_3d_files() -> List[str]:
    """Cari *.glb/*.gltf prioritas di root dan subfolder umum."""
    try:
        here = pathlib.Path(__file__).parent.resolve()
    except Exception:
        here = pathlib.Path(os.getcwd()).resolve()

    exts = (".glb", ".gltf")
    cands: List[str] = [
        str(here / DEFAULT_GLB_PRIMARY),
        str(here / DEFAULT_GLB_FALLBACK),
        DEFAULT_GLB_PRIMARY, DEFAULT_GLB_FALLBACK,
    ]
    for sub in ("assets", "models", "static", "public"):
        p = here / sub
        if p.exists():
            for e in exts:
                cands += [str(pp.resolve()) for pp in p.glob(f"*{e}")]
            for name in (DEFAULT_GLB_PRIMARY, DEFAULT_GLB_FALLBACK):
                cands.append(str((p / name).resolve()))
    try:
        for p in glob.glob("**/*.glb", recursive=True)[:50]:
            cands.append(str(pathlib.Path(p).resolve()))
        for p in glob.glob("**/*.gltf", recursive=True)[:50]:
            cands.append(str(pathlib.Path(p).resolve()))
    except Exception:
        pass

    seen, out = set(), []
    for p in cands:
        if not p: continue
        try: ap = str(pathlib.Path(p).resolve())
        except Exception: ap = p
        if ap in seen: continue
        if os.path.exists(ap):
            seen.add(ap); out.append(ap)
    return out

def _file_to_data_url(path: str) -> str:
    ext = pathlib.Path(path).suffix.lower()
    mime = "model/gltf-binary" if ext == ".glb" else "model/gltf+json"
    with open(path, "rb") as f:
        b = f.read()
    b64 = base64.b64encode(b).decode()
    return f"data:{mime};base64,{b64}"

def _resolve_src_from_path(path_or_url: str) -> Tuple[str, str, int]:
    """(mode, src, size_bytes) -> 'url' | 'data' | 'too_big'"""
    s = (path_or_url or "").strip()
    if s.startswith(("http://", "https://", "data:")):
        return "url", s, -1
    if os.path.exists(s):
        size = os.path.getsize(s)
        if size <= MAX_INLINE_BYTES:
            return "data", _file_to_data_url(s), size
        else:
            return "too_big", s, size
    return "url", "https://modelviewer.dev/shared-assets/models/Astronaut.glb", -1

# ========== Three.js Multi-Viewer (GLB/GLTF/OBJ/STL/PLY/FBX/3MF + Sketchfab) ==========
def _render_three_multi(mode: str, src: str = "", upload_info: dict = None,
                        width=260, height=240, sketchfab_id_or_url: str = ""):
    """
    mode:
      - 'local'   : src adalah dataURL/url dari file folder (GLB/GLTF)
      - 'upload'  : upload_info = {'name': 'file.ext', 'b64': '...'} (autom. pilih loader)
      - 'sketchfab': sketchfab_id_or_url di-embed via iframe
    """
    if mode == "sketchfab":
        # Ambil ID dari URL (format umum: https://sketchfab.com/3d-models/<slug>-<id>)
        sf = sketchfab_id_or_url.strip()
        if "sketchfab.com" in sf and "-" in sf:
            sf = sf.rsplit("-", 1)[-1]
        iframe = f"""
<div style="width:{width}px;height:{height}px;border-radius:12px;overflow:hidden;border:1px solid rgba(255,255,255,.12)">
<iframe title="Sketchfab"
    width="100%" height="100%" frameborder="0" allow="autoplay; fullscreen; xr-spatial-tracking"
    src="https://sketchfab.com/models/{sf}/embed?autostart=1&ui_theme=dark&annotation_cycle=1">
</iframe>
</div>
"""
        components.html(iframe, height=height+16)
        return

    # Untuk 'local' gunakan src (data/url). Untuk 'upload' kita kirim b64 + nama file.
    base64_payload = ""
    fname = ""
    if mode == "upload" and upload_info:
        base64_payload = upload_info.get("b64","")
        fname = upload_info.get("name","").lower()

    is_data = src.startswith("data:")
    src_b64 = ""
    if is_data:
        try:
            src_b64 = src.split("base64,", 1)[1]
        except Exception:
            src_b64 = ""

    html = """
<div id="tjs-wrap" style="width:{w}px;height:{h}px;border-radius:12px;
  border:1px solid rgba(255,255,255,.12);background:#000;overflow:hidden;position:relative">
  <div id="tjs-msg" style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;
       color:#8b93a6;font:12px/1.2 Inter,system-ui">Loading 3D…</div>
  <canvas id="tjs-canvas" style="width:100%;height:100%;display:block"></canvas>
</div>

<script type="module">
(async () => {{
  const msg   = document.getElementById('tjs-msg');
  const canvas= document.getElementById('tjs-canvas');

  const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl');
  if (!gl) {{ msg.innerHTML = "WebGL mati. Aktifkan hardware acceleration."; return; }}

  function loadScript(type, src) {{
    return new Promise((res, rej) => {{
      const s = document.createElement('script');
      s.type = type; s.src = src; s.onload = res; s.onerror = () => rej(new Error('gagal muat ' + src));
      document.head.appendChild(s);
    }});
  }}

  // Core + semua loader yang dibutuhkan
  await loadScript('text/javascript', 'https://unpkg.com/three@0.152.2/build/three.min.js');

  const GLTF  = await import('https://unpkg.com/three@0.152.2/examples/jsm/loaders/GLTFLoader.js');
  const DRACO = await import('https://unpkg.com/three@0.152.2/examples/jsm/loaders/DRACOLoader.js');
  const KTX2  = await import('https://unpkg.com/three@0.152.2/examples/jsm/loaders/KTX2Loader.js');
  const OBJL  = await import('https://unpkg.com/three@0.152.2/examples/jsm/loaders/OBJLoader.js');
  const STLL  = await import('https://unpkg.com/three@0.152.2/examples/jsm/loaders/STLLoader.js');
  const PLYL  = await import('https://unpkg.com/three@0.152.2/examples/jsm/loaders/PLYLoader.js');
  const FBXL  = await import('https://unpkg.com/three@0.152.2/examples/jsm/loaders/FBXLoader.js');
  const MF3L  = await import('https://unpkg.com/three@0.152.2/examples/jsm/loaders/3MFLoader.js');
  const CTRL  = await import('https://unpkg.com/three@0.152.2/examples/jsm/controls/OrbitControls.js');

  const THREE = window.THREE;

  const renderer = new THREE.WebGLRenderer({{ canvas, antialias:true, alpha:false }});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio||1, 2));
  renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
  renderer.outputEncoding = THREE.sRGBEncoding;
  renderer.physicallyCorrectLights = true;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x000000);

  const camera = new THREE.PerspectiveCamera(50, canvas.clientWidth / canvas.clientHeight, 0.01, 5000);
  camera.position.set(2.2, 1.4, 2.6);

  const controls = new CTRL.OrbitControls(camera, canvas);
  controls.enableDamping = true;

  scene.add(new THREE.AmbientLight(0xffffff, 0.65));
  const dir = new THREE.DirectionalLight(0xffffff, 1.2);
  dir.position.set(3,4,5);
  scene.add(dir);

  function resize() {{
    const w = canvas.clientWidth, h = canvas.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h; camera.updateProjectionMatrix();
  }}
  new ResizeObserver(resize).observe(canvas);

  const MODE = {MODE};
  const SRC  = {SRC};
  const SRC_B64 = {SRC_B64};
  const UPLOAD_NAME = {UPLOAD_NAME};
  const UPLOAD_B64  = {UPLOAD_B64};

  function extOf(name) {{
    const i = name.lastIndexOf('.');
    return i>=0 ? name.slice(i+1).toLowerCase() : '';
  }}

  function b64ToUrl(b64, mime) {{
    const bin = atob(b64); const bytes = new Uint8Array(bin.length);
    for (let i=0;i<bin.length;i++) bytes[i] = bin.charCodeAt(i);
    return URL.createObjectURL(new Blob([bytes], {{type: mime}}));
  }}

  async function loadAny(url, ext) {{
    ext = ext || '';
    let root = null;

    if (ext === 'glb' || ext === 'gltf') {{
      const loader = new GLTF.GLTFLoader();
      const draco  = new DRACO.DRACOLoader();
      draco.setDecoderPath('https://www.gstatic.com/draco/v1/decoders/');
      loader.setDRACOLoader(draco);

      const ktx2   = new KTX2.KTX2Loader();
      ktx2.setTranscoderPath('https://unpkg.com/three@0.152.2/examples/jsm/libs/basis/');
      ktx2.detectSupport(renderer);
      loader.setKTX2Loader(ktx2);

      const gltf = await loader.loadAsync(url);
      root = gltf.scene;
    }} else if (ext === 'obj') {{
      const loader = new OBJL.OBJLoader();
      root = await loader.loadAsync(url);
    }} else if (ext === 'stl') {{
      const loader = new STLL.STLLoader();
      const geo = await loader.loadAsync(url);
      const mat = new THREE.MeshStandardMaterial({{color:0xcccccc, metalness:0.2, roughness:0.6}});
      root = new THREE.Mesh(geo, mat);
    }} else if (ext === 'ply') {{
      const loader = new PLYL.PLYLoader();
      const geo = await loader.loadAsync(url);
      geo.computeVertexNormals();
      const mat = new THREE.MeshStandardMaterial({{color:0xcccccc, flatShading:false}});
      root = new THREE.Mesh(geo, mat);
    }} else if (ext === 'fbx') {{
      const loader = new FBXL.FBXLoader();
      root = await loader.loadAsync(url);
    }} else if (ext === '3mf') {{
      const loader = new MF3L.ThreeMFLoader();
      root = await loader.loadAsync(url);
    }} else {{
      // default coba GLTF
      const loader = new GLTF.GLTFLoader();
      const gltf = await loader.loadAsync(url);
      root = gltf.scene;
    }}

    return root;
  }}

  try {{
    let url = '';
    let ext = '';

    if (MODE === 'local') {{
      if (SRC.startsWith('data:') && SRC_B64) {{
        url = b64ToUrl(SRC_B64, 'model/gltf-binary');
        ext = 'glb';
      }} else {{
        url = SRC; // http/https
        ext = 'glb';
      }}
    }} else if (MODE === 'upload') {{
      const e = extOf(UPLOAD_NAME);
      ext = e;
      let mime = 'application/octet-stream';
      if (e==='glb') mime='model/gltf-binary';
      else if (e==='gltf') mime='model/gltf+json';
      else if (e==='stl') mime='model/stl';
      else if (e==='obj') mime='text/plain';
      else if (e==='ply') mime='application/octet-stream';
      else if (e==='fbx') mime='application/octet-stream';
      else if (e==='3mf') mime='application/octet-stream';
      url = b64ToUrl(UPLOAD_B64, mime);
    }}

    const root = await loadAny(url, ext);
    if (!root) throw new Error('Root kosong');

    scene.add(root);
    // Auto frame
    const box = new THREE.Box3().setFromObject(root);
    const size = box.getSize(new THREE.Vector3()).length();
    const center = box.getCenter(new THREE.Vector3());
    root.position.sub(center);
    camera.near = Math.max(0.01, size/100); camera.far = Math.max(1000, size*100); camera.updateProjectionMatrix();
    camera.position.copy(center).add(new THREE.Vector3(1.5*size, 0.8*size, 1.5*size));
    controls.target.set(0,0,0);

    msg?.remove();
  }} catch (e) {{
    console.error(e);
    msg.innerHTML = "Gagal muat 3D: " + (e?.message || e);
  }}

  function tick() {{
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }}
  tick();
}})();
</script>
    """.format(
        w=width, h=height,
        MODE=json.dumps(mode),
        SRC=json.dumps(src),
        SRC_B64=json.dumps(src_b64),
        UPLOAD_NAME=json.dumps(fname),
        UPLOAD_B64=json.dumps(base64_payload),
    )
    components.html(html, height=height+18, scrolling=False)

# ========== Paths untuk fitur lain ==========
DB_PATH = "users.db"
MODEL_PATH = "model.pkl"
DATASET_PATH = "toyota.csv"

# ========== Utils ==========
def _db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""
      CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        email TEXT UNIQUE, phone TEXT, username TEXT, pwdhash TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
      )
    """)
    return con

def _hash(p: str) -> str:
    return hashlib.sha256(("st-salt-2025"+p).encode()).hexdigest()

def create_user(email, pwd, phone="", username="") -> Tuple[bool,str]:
    try:
        con = _db()
        con.execute("INSERT INTO users(email,phone,username,pwdhash) VALUES(?,?,?,?)",
                    (email.lower().strip(), phone.strip(), username.strip(), _hash(pwd)))
        con.commit(); con.close()
        return True, "Akun berhasil dibuat. Silakan login."
    except sqlite3.IntegrityError:
        return False, "Email sudah terdaftar."
    except Exception as e:
        return False, f"Gagal membuat akun: {e}"

def verify_user(email_or_phone, pwd) -> bool:
    con = _db()
    row = con.execute("""
      SELECT id FROM users
      WHERE (LOWER(email)=LOWER(?) OR phone=?)
      AND pwdhash=? LIMIT 1
    """,(email_or_phone.lower().strip(), email_or_phone.strip(), _hash(pwd))).fetchone()
    con.close()
    return bool(row)

def rupiah(x: float) -> str:
    try: return f"Rp {x:,.0f}".replace(",", ".")
    except: return "Rp -"

@st.cache_resource
def load_model_if_exists(path: str):
    if os.path.exists(path):
        try: return pd.read_pickle(path)
        except Exception: pass
    lr=LinearRegression(); X=np.random.rand(30,3); y=np.random.rand(30); return lr.fit(X,y)

def prepare_input(form_data: Dict[str, Any], example_schema: Dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame([{k: form_data.get(k, v) for k, v in example_schema.items()}])

def save_to_dataset(input_df: pd.DataFrame, prediction: float, path: str):
    df_to_save = input_df.copy(); df_to_save["prediction"]=prediction
    if os.path.exists(path):
        try: dataset = pd.read_csv(path)
        except Exception: dataset = pd.DataFrame()
        dataset = pd.concat([dataset, df_to_save], ignore_index=True)
    else:
        dataset = df_to_save
    dataset.to_csv(path, index=False); return dataset

def load_dataset() -> pd.DataFrame:
    try: return pd.read_csv(DATASET_PATH)
    except Exception: return pd.DataFrame()

def dataset_summary(df: pd.DataFrame) -> str:
    if df.empty: return "Dataset kosong/tidak dimuat."
    cols = ", ".join(df.columns.tolist())
    s = f"Kolom: {cols}."
    if "model" in df.columns:
        uniq = sorted(df["model"].dropna().astype(str).unique().tolist())
        if uniq: s += f" Contoh model: {', '.join(uniq[:18])}."
    return s

# ===== Gemini helpers (streaming-like) =====
def gemini_text(prompt: str, context: str) -> str:
    if not HAVE_GENAI: return ""
    api = GEMINI_ENV or st.session_state.get("MANUAL_GEMINI_KEY","")
    if not api: return ""
    try:
        genai.configure(api_key=api)
        model = genai.GenerativeModel("gemini-2.5-flash")
        resp = model.generate_content(f"Context:\n{context}\n\nUser:\n{prompt}")
        return (getattr(resp,"text","") or "").strip()
    except Exception:
        return ""

def stream_text_chunks(text: str) -> Generator[str, None, None]:
    for ch in text:
        yield ch
        time.sleep(0.006)

def gemini_vision_describe(image_bytes: bytes) -> str:
    if not HAVE_GENAI: return ""
    api = GEMINI_ENV or st.session_state.get("MANUAL_GEMINI_KEY","")
    if not api: return ""
    try:
        genai.configure(api_key=api)
        image_part = {"mime_type": "image/jpeg", "data": image_bytes}
        model = genai.GenerativeModel("gemini-2.5-flash")
        prompt = ("Identifikasi mobil pada foto ini (perkiraan merek, model, tahun kisaran, warna, ciri khas). "
                  "Jika tidak yakin, katakan 'perkiraan'.")
        resp = model.generate_content([prompt, image_part])
        return (getattr(resp,"text","") or "").strip()
    except Exception:
        return ""

# =========== AUTH UI ===========
def auth_view():
    st.markdown('<div class="auth-card">', unsafe_allow_html=True)
    st.markdown('<div class="auth-title">Login Form</div>', unsafe_allow_html=True)
    mode = st.session_state.get("AUTH_MODE","login")
    if mode=="login":
        with st.form("login_form", clear_on_submit=False):
            st.markdown('<div class="n-input">', unsafe_allow_html=True)
            st.markdown('<div class="input-wrap"><div class="input-ico">👤</div>', unsafe_allow_html=True)
            user = st.text_input("Email or Phone", key="login_user", label_visibility="collapsed", placeholder="Email or Phone")
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown('<div class="input-wrap"><div class="input-ico">🔒</div>', unsafe_allow_html=True)
            pwd = st.text_input("Password", key="login_pwd", type="password", label_visibility="collapsed", placeholder="Password")
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown('<div style="margin:6px 2px 14px;"><span class="helper"><a class="auth-link" href="#">Forgot Password?</a></span></div>', unsafe_allow_html=True)
            submitted = st.form_submit_button("Sign in", use_container_width=True)
        st.markdown('<div class="helper" style="text-align:center;">Not a member? <a class="auth-link" href="#">signup now</a></div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("🔑 Forgot Password?", use_container_width=True):
                st.info("Hubungi admin untuk reset password atau daftar akun baru.")
        with c2:
            if st.button("📝 Signup now", use_container_width=True):
                st.session_state["AUTH_MODE"]="register"; st.rerun()
        if submitted:
            if not user or not pwd:
                st.error("Lengkapi Email/Phone dan Password.")
            elif verify_user(user, pwd):
                st.session_state["AUTH_USER"] = user
                st.success("Login berhasil."); time.sleep(0.5); st.rerun()
            else:
                st.error("Email/Phone atau password salah.")
    else:
        st.markdown('<div class="auth-title" style="margin-top:-6px;">Register</div>', unsafe_allow_html=True)
        with st.form("reg_form"):
            st.markdown('<div class="n-input">', unsafe_allow_html=True)
            st.markdown('<div class="input-wrap"><div class="input-ico">📧</div>', unsafe_allow_html=True)
            email = st.text_input("Email", key="reg_email", label_visibility="collapsed", placeholder="Email")
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown('<div class="input-wrap"><div class="input-ico">📱</div>', unsafe_allow_html=True)
            phone = st.text_input("Phone (optional)", key="reg_phone", label_visibility="collapsed", placeholder="Phone (optional)")
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown('<div class="input-wrap"><div class="input-ico">🙂</div>', unsafe_allow_html=True)
            uname = st.text_input("Username (optional)", key="reg_uname", label_visibility="collapsed", placeholder="Username (optional)")
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown('<div class="input-wrap"><div class="input-ico">🔒</div>', unsafe_allow_html=True)
            p1 = st.text_input("Password", type="password", key="reg_p1", label_visibility="collapsed", placeholder="Password")
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown('<div class="input-wrap"><div class="input-ico">🔒</div>', unsafe_allow_html=True)
            p2 = st.text_input("Confirm Password", type="password", key="reg_p2", label_visibility="collapsed", placeholder="Confirm Password")
            st.markdown('</div>', unsafe_allow_html=True)
            ok = st.form_submit_button("Create account", use_container_width=True)
        st.markdown('<div class="helper" style="text-align:center;">Sudah punya akun? <a class="auth-link" href="#">Sign in</a></div>', unsafe_allow_html=True)
        if st.button("⬅ Back to Sign in", use_container_width=True):
            st.session_state["AUTH_MODE"]="login"; st.rerun()
        if ok:
            if not email or "@" not in email or not p1:
                st.error("Email valid & password wajib.")
            elif p1 != p2:
                st.error("Konfirmasi password tidak cocok.")
            else:
                ok,msg = create_user(email,p1,phone,uname)
                st.success(msg) if ok else st.error(msg)
    st.markdown('</div>', unsafe_allow_html=True)

# =========== APP MAIN ===========
def main_app():
    st.markdown('<div class="topbar"><span class="brand">🚘 Prediksi Harga + Chat AI</span> '
                '<span class="helper">• Tekan <span class="kbd">Enter</span> untuk kirim</span></div>', unsafe_allow_html=True)

    # ===== Sidebar
    with st.sidebar:
        st.subheader("🤖 AI Settings")
        if not HAVE_GENAI:
            st.error("Install: `pip install google-generativeai` untuk aktifkan Gemini.")
        st.text_input("Gemini API Key (opsional)", type="password", key="MANUAL_GEMINI_KEY")

        st.divider()
        st.subheader("🧊 3D Viewer (pilih mode)")

        mode = st.radio("Mode tampilan", ["Local/Folder", "Upload 3D File", "Sketchfab"], horizontal=True)

        if mode == "Local/Folder":
            files = _list_3d_files()
            if files:
                choice = st.selectbox("Pilih GLB/GLTF dari folder", files, index=0, format_func=lambda p: pathlib.Path(p).name)
                size = os.path.getsize(choice)
                m, src, _sz = _resolve_src_from_path(choice)
                st.caption(f"Found: {choice} • Size: {size/1_000_000:.2f} MB • Mode: {m.upper()}")
                _render_three_multi("local", src=src, width=260, height=240)
            else:
                st.warning("Tidak menemukan GLB/GLTF. Taruh file di folder yang sama atau subfolder assets/models/static/public.")
                _render_three_multi("local", src="https://modelviewer.dev/shared-assets/models/Astronaut.glb", width=260, height=240)

        elif mode == "Upload 3D File":
            up = st.file_uploader("Upload GLB/GLTF/OBJ/STL/PLY/FBX/3MF", type=["glb","gltf","obj","stl","ply","fbx","3mf"])
            if up is not None:
                b = up.read()
                b64 = base64.b64encode(b).decode()
                info = {"name": up.name, "b64": b64}
                st.caption(f"Uploaded: {up.name} • Size: {len(b)/1_000_000:.2f} MB")
                _render_three_multi("upload", upload_info=info, width=260, height=240)
            else:
                st.info("Silakan upload file 3D untuk ditampilkan.")

        else:  # Sketchfab
            sf = st.text_input("Sketchfab URL atau ID model", placeholder="https://sketchfab.com/3d-models/xxx-<id> atau langsung <id>")
            if sf:
                _render_three_multi("sketchfab", sketchfab_id_or_url=sf, width=260, height=240)
            else:
                st.info("Tempel URL/ID Sketchfab di atas untuk menampilkan model.")

        st.divider()
        st.subheader("📷 Deteksi Mobil (kamera)")
        cam = st.camera_input("Ambil foto mobil")
        if cam is not None:
            bytes_img = cam.getvalue()
            if HAVE_GENAI and (GEMINI_ENV or st.session_state.get("MANUAL_GEMINI_KEY","")):
                desc = gemini_vision_describe(bytes_img)
                st.success(desc or "Tidak mendapat jawaban dari Gemini.")
            else:
                st.info("Gemini Vision belum aktif. Masukkan API key di atas.")

        st.divider()
        st.subheader("📁 Dataset & Model")
        st.write(f"model.pkl: {'✅' if os.path.exists('model.pkl') else '❌'}")
        st.write(f"toyota.csv: {'✅' if os.path.exists('toyota.csv') else '❌'}")
        up_model = st.file_uploader("Upload model.pkl", type=["pkl"])
        if up_model:
            open("model.pkl","wb").write(up_model.read()); st.success("model.pkl tersimpan")
        up_csv = st.file_uploader("Upload toyota.csv", type=["csv"])
        if up_csv:
            df_tmp = pd.read_csv(up_csv); df_tmp.to_csv("toyota.csv", index=False); st.success("toyota.csv tersimpan")

        st.divider()
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state["AUTH_USER"] = None
            st.rerun()

    # ===== Load resources
    model = load_model_if_exists("model.pkl")
    try:
        df = pd.read_csv("toyota.csv")
        st.sidebar.success(f"📊 Dataset dimuat ({len(df)} baris)")
    except Exception as e:
        df = pd.DataFrame()
        st.sidebar.warning(f"Gagal memuat dataset: {e}")

    # ===== Prediction
    st.markdown("### Form Prediksi")
    c1,c2,c3,c4 = st.columns([1,1,1,1])
    example = {"model":"Avanza","year":2020,"transmission":"Manual","mileage":15000,"fuelType":"Bensin","tax":1500000,"mpg":14.5,"engineSize":1.3}
    models = df["model"].dropna().astype(str).unique().tolist() if not df.empty and "model" in df.columns else ["Avanza","Yaris","Rush"]
    with c1: m = st.selectbox("Model Mobil", models)
    with c2: y = st.number_input("Tahun Produksi", 1990, 2026, example["year"])
    with c3: t = st.selectbox("Transmisi", ["Manual","Automatic"])
    with c4: km = st.number_input("Jarak Tempuh (km)", 0, 500000, example["mileage"])
    c5,c6,c7 = st.columns([1,1,1])
    with c5: fuel = st.selectbox("Bahan Bakar", ["Bensin","Diesel","Hybrid"])
    with c6: pajak = st.number_input("Pajak Tahunan (Rp)", 0, 10000000, example["tax"])
    with c7: mpg = st.number_input("Efisiensi BBM (km/l)", 0.0, 100.0, example["mpg"])
    cc = st.slider("Kapasitas Mesin (L)", 0.0, 5.0, example["engineSize"], .1)
    if st.button("🚀 Prediksi Harga"):
        X = prepare_input({"model":m,"year":y,"transmission":t,"mileage":km,"fuelType":fuel,"tax":pajak,"mpg":mpg,"engineSize":cc}, example)
        try:
            pred = model.predict(X)
            price = float(pred[0]) if hasattr(pred,"__iter__") else float(pred)
            st.session_state["last_prediction"]=price
            st.session_state["last_input"]=X.iloc[0].to_dict()
            save_to_dataset(X, price, "toyota.csv")
            st.success(f"Perkiraan harga {m}: {rupiah(price*20000)} (≈ £{price:,.2f})")
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")

    st.divider()

    # ===== Chat (stream)
    st.markdown("### Chat Asisten (Enter untuk kirim)")
    st.markdown('<div id="chat-wrap"><div class="chat-layer">', unsafe_allow_html=True)

    st.session_state.setdefault("messages", [])
    for role, msg in st.session_state.messages:
        with st.chat_message(role):
            st.markdown(msg)

    def smart_tools(query: str) -> bool:
        q = query.lower()
        if any(k in q for k in ["kolom","columns","schema","fitur apa"]):
            if df.empty:
                st.chat_message("assistant").write("Dataset belum dimuat.")
            else:
                with st.chat_message("assistant"):
                    st.write("Berikut kolom dataset:")
                    st.dataframe(pd.DataFrame({"columns": df.columns}), use_container_width=True)
            return True
        if any(k in q for k in ["lihat data","tampilkan data","head","preview","sample"]):
            if df.empty:
                st.chat_message("assistant").write("Dataset belum dimuat.")
            else:
                with st.chat_message("assistant"):
                    st.write("Cuplikan 10 baris pertama:")
                    st.dataframe(df.head(10), use_container_width=True)
            return True
        if any(k in q for k in ["ringkas","statistik","describe","summary"]):
            if df.empty:
                st.chat_message("assistant").write("Dataset belum dimuat.")
            else:
                with st.chat_message("assistant"):
                    st.write(dataset_summary(df))
                    st.dataframe(df.describe(include="all").T.fillna(""), use_container_width=True)
            return True
        if "model" in q and ("cari" in q or "filter" in q):
            if df.empty or "model" not in df.columns:
                st.chat_message("assistant").write("Dataset belum siap atau kolom `model` tidak ada.")
            else:
                ask = q.replace("cari","").replace("filter","")
                uniq = df["model"].dropna().astype(str).unique().tolist()
                if uniq:
                    best = difflib.get_close_matches(ask, [u.lower() for u in uniq], n=1, cutoff=0.4)
                    target = best[0] if best else ""
                    if target:
                        real = next((u for u in uniq if u.lower()==target), target)
                        with st.chat_message("assistant"):
                            st.write(f"Hasil untuk model mendekati **{real}**:")
                            st.dataframe(df[df["model"].astype(str).str.lower()==real.lower()].head(20), use_container_width=True)
                    else:
                        st.chat_message("assistant").write("Tidak menemukan model yang cocok. Coba sebutkan nama yang lebih spesifik.")
            return True
        return False

    user_input = st.chat_input("Tulis pertanyaanmu…")
    if user_input:
        st.session_state.messages.append(("user", user_input))
        with st.chat_message("user"):
            st.markdown(user_input)

        handled = smart_tools(user_input)
        if not handled:
            ctx = dataset_summary(df)
            raw = gemini_text(user_input, ctx) if HAVE_GENAI else ""
            if not raw:
                if "harga" in user_input.lower() and not st.session_state.get("last_prediction"):
                    raw = ("Untuk estimasi harga, sebutkan **model, tahun, transmisi, kilometer**. "
                           "Atau isi form prediksi di atas ya.")
                else:
                    raw = "Siap. Kamu bisa ketik: *tampilkan kolom*, *preview*, *ringkas*, atau *cari model Avanza*."
            with st.chat_message("assistant"):
                ph = st.empty()
                out = ""
                for token in stream_text_chunks(raw):
                    out += token
                    ph.markdown(out)
                st.session_state.messages.append(("assistant", out))

    st.markdown('</div></div>', unsafe_allow_html=True)

# ===== Router
if st.session_state.get("AUTH_USER"):
    main_app()
else:
    auth_view()
