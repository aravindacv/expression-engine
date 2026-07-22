// ============================================================
// face-capture.js — live webcam performance capture for
// Expression Engine, using MediaPipe FaceLandmarker.
//
// Everything here runs entirely client-side (WASM in-browser).
// No video frame is ever uploaded anywhere.
//
// Requires: expression-engine.html to already have loaded
// MediaPipe via the <script type="module"> import in <head>
// (sets window.MP), and to already define applyExpression()
// in its own inline <script> block (this file calls it).
// ============================================================

// ---- Stage 1: camera permission + video element ----
let webcamStream = null;
const videoEl = document.getElementById('webcam');
const statusEl = document.getElementById('webcam-status');
const camStatusBtn = document.getElementById('cam-toggle-btn'); // the only toggle now — lives in the status bar
const frontWrap = document.getElementById('webcam-front-wrap'); // preview + capture button, shown directly on the main screen

// NOTE: continuous webcam auto-detection intentionally has NO voice — that's
// handled on the main script side (expression-engine.html passes a
// skipVoice flag for source==='webcam'), since Chrome reliably blocks speech
// from a background frame-loop trigger regardless of unlock tricks. The
// "Capture & Send" button below is a real click, so it gets full voice
// naturally with no special handling needed.

async function enableWebcam(){
  frontWrap.style.display = 'flex'; // show the widget immediately so status text is visible during setup, not just on success

  // Step 1: camera permission — isolated so we know if THIS is what failed.
  try{
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: { width:320, height:240 } });
  }catch(err){
    console.error('Camera permission error:', err.name, err.message);
    if(err.name === 'NotAllowedError'){
      statusEl.textContent = 'Camera permission denied — check your browser\'s site permissions.';
    } else if(err.name === 'NotFoundError'){
      statusEl.textContent = 'No camera found on this device.';
    } else if(err.name === 'NotReadableError'){
      statusEl.textContent = 'Camera is in use by another app.';
    } else {
      statusEl.textContent = `Camera error: ${err.name || err.message}`;
    }
    return;
  }

  videoEl.srcObject = webcamStream;
  await videoEl.play();

  // Step 2: MediaPipe model loading — isolated separately, since this can
  // fail even when the camera itself works fine (network/CDN issues).
  statusEl.textContent = 'Loading model…';
  try{
    await initFaceLandmarker();
  }catch(err){
    console.error('MediaPipe model load error:', err);
    statusEl.textContent = 'Model failed to load — check your internet connection and the browser console (F12) for details.';
    disableWebcam();
    return;
  }

  statusEl.textContent = 'Camera on — make an expression!';
  camStatusBtn.classList.add('cam-on');
  document.getElementById('webcam-capture-btn').disabled = false;
  startFaceLoop();
}

function disableWebcam(){
  if(webcamStream){
    webcamStream.getTracks().forEach(track => track.stop());
    webcamStream = null;
  }
  frontWrap.style.display = 'none';
  document.getElementById('webcam-capture-btn').disabled = true;
  camStatusBtn.classList.remove('cam-on');
}

function toggleWebcam(){
  if(webcamStream) disableWebcam();
  else enableWebcam();
}
camStatusBtn.addEventListener('click', toggleWebcam);

// ---- Stage 2: load the Face Landmarker model ----
let faceLandmarker = null;

async function initFaceLandmarker(){
  if(faceLandmarker) return; // already loaded, don't reload on re-enable
  const { FaceLandmarker, FilesetResolver } = window.MP;
  const filesetResolver = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  faceLandmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
      delegate: "GPU" // falls back to CPU automatically if unsupported
    },
    outputFaceBlendshapes: true,
    runningMode: "VIDEO",
    numFaces: 1
  });
}

// ---- Stage 3: the detection loop ----
let lastVideoTime = -1;

function startFaceLoop(){
  requestAnimationFrame(detectFrame);
}

// Cache the most recent result here, so the manual Capture button can reuse
// it instead of calling detectForVideo() a second time on the same
// MediaPipe instance — calling it from two places concurrently (the
// continuous loop AND a manual click) violates MediaPipe VIDEO mode's
// requirement for strictly sequential timestamps, which was very likely
// causing the Capture button to silently fail.
let latestBlendshapeCategories = null;

function detectFrame(){
  // Stop the loop cleanly if the camera was turned off.
  if(!webcamStream) return;

  if(faceLandmarker && videoEl.currentTime !== lastVideoTime){
    lastVideoTime = videoEl.currentTime;
    try{
      const result = faceLandmarker.detectForVideo(videoEl, performance.now());
      if(result.faceBlendshapes && result.faceBlendshapes.length > 0){
        latestBlendshapeCategories = result.faceBlendshapes[0].categories;
        handleBlendshapes(latestBlendshapeCategories);
      } else {
        latestBlendshapeCategories = null;
      }
    }catch(err){
      console.error('Face detection error:', err);
    }
  }
  requestAnimationFrame(detectFrame);
}

// ---- Stage 4: map blendshapes to your existing expression keys ----
// Start simple (threshold rules). The natural v2 here is replacing this
// if/else block with a small trained classifier over the blendshape vector.
// Pure function — just classifies, doesn't trigger anything itself, so it
// can be reused by both the continuous loop AND the one-shot capture button.
function classifyBlendshapes(categories){
  const score = name => (categories.find(c => c.categoryName === name)?.score) || 0;

  const jawOpen = score('jawOpen');
  const smile = (score('mouthSmileLeft') + score('mouthSmileRight')) / 2;
  const browUp = (score('browInnerUp') + score('browOuterUpLeft') + score('browOuterUpRight')) / 3;
  const browDown = (score('browDownLeft') + score('browDownRight')) / 2;
  const eyeWide = (score('eyeWideLeft') + score('eyeWideRight')) / 2;

  if(jawOpen > 0.5 && browUp > 0.4) return 'surprised';
  if(smile > 0.5) return 'happy';
  if(browDown > 0.4) return 'angry';
  if(eyeWide > 0.5 && jawOpen > 0.3) return 'scream';
  return 'neutral';
}

function handleBlendshapes(categories){
  triggerFromWebcam(classifyBlendshapes(categories));
  driveParametricLabFromWebcam(categories);
}

// ---- Step 1: continuous blendshape → parameter mapping ----
// This replaces "pick 1 of 4 categories" with 9 continuous numbers, feeding
// the Parametric Rig Lab directly. Still hand-authored formulas (e.g.
// mouthCurve = smile - frown), NOT a learned model — that's the honest next
// step after this one. Blush/tears/sweat have no physical blendshape
// correlate, so they're left at 0 rather than faked.
function blendshapesToParams(categories){
  const score = name => (categories.find(c => c.categoryName === name)?.score) || 0;
  const clamp = (v, min, max) => Math.max(min, Math.min(max, v));

  const blinkAvg   = (score('eyeBlinkLeft') + score('eyeBlinkRight')) / 2;
  const wideAvg     = (score('eyeWideLeft') + score('eyeWideRight')) / 2;
  const browUpAvg   = (score('browOuterUpLeft') + score('browOuterUpRight')) / 2;
  const browInner   = score('browInnerUp');
  const browDownAvg = (score('browDownLeft') + score('browDownRight')) / 2;
  const smileAvg    = (score('mouthSmileLeft') + score('mouthSmileRight')) / 2;
  const frownAvg    = (score('mouthFrownLeft') + score('mouthFrownRight')) / 2;
  const jawOpen      = score('jawOpen');
  const pucker        = score('mouthPucker');

  const eyeOpen    = clamp(1 - blinkAvg * 1.3 + wideAvg * 0.6, 0, 1.6);
  const browAngle  = clamp((browUpAvg + browInner) / 2 - browDownAvg, -1, 1);
  const browHeight = clamp(browInner - browDownAvg, -1, 1);
  const mouthOpen  = clamp(jawOpen, 0, 1);
  const mouthCurve = clamp(smileAvg - frownAvg, -1, 1);
  const mouthWidth = clamp(1 + smileAvg * 0.4 - pucker * 0.3, 0.5, 1.5);

  return {
    eyeOpen, browAngle, browHeight, mouthOpen, mouthCurve, mouthWidth,
    blush: 0, tears: 0, sweat: 0,
    tilt: browAngle * 5 // a small stylistic touch, not a real detected signal
  };
}

// Raw feature extraction, shared by both the hand-formula path and the
// trained-model path — same 9 numbers, same order the model was trained on.
function extractFeatures(categories){
  const score = name => (categories.find(c => c.categoryName === name)?.score) || 0;
  return [
    (score('eyeBlinkLeft') + score('eyeBlinkRight')) / 2,       // blinkAvg
    (score('eyeWideLeft') + score('eyeWideRight')) / 2,          // wideAvg
    (score('browOuterUpLeft') + score('browOuterUpRight')) / 2,  // browUpAvg
    score('browInnerUp'),                                          // browInner
    (score('browDownLeft') + score('browDownRight')) / 2,        // browDownAvg
    (score('mouthSmileLeft') + score('mouthSmileRight')) / 2,    // smileAvg
    (score('mouthFrownLeft') + score('mouthFrownRight')) / 2,    // frownAvg
    score('jawOpen'),                                                // jawOpen
    score('mouthPucker')                                             // pucker
  ];
}

function driveParametricLabFromWebcam(categories){
  const toggle = document.getElementById('param-live-toggle');
  if(!toggle || !toggle.checked) return;
  if(typeof renderParams !== 'function') return; // main script not loaded yet, or param lab absent

  const features = extractFeatures(categories);
  const useModelToggle = document.getElementById('use-learned-model-toggle');
  let p = null;

  if(useModelToggle && useModelToggle.checked && typeof predictWithLearnedModel === 'function'){
    p = predictWithLearnedModel(features);
  }
  if(!p){
    p = blendshapesToParams(categories); // fall back to hand formula if no trained model yet
  }

  renderParams(p);
  if(typeof syncSlidersToParams === 'function') syncSlidersToParams(p);

  const readout = document.getElementById('param-live-readout');
  if(readout){
    const source = (useModelToggle && useModelToggle.checked && LEARNED_MODEL_AVAILABLE()) ? '[learned model] ' : '[hand formula] ';
    readout.textContent = source + Object.entries(p)
      .filter(([k]) => k !== 'tilt')
      .map(([k, v]) => `${k}:${v.toFixed(2)}`)
      .join('  ');
  }
}

function LEARNED_MODEL_AVAILABLE(){
  try{ return typeof predictWithLearnedModel === 'function' && predictWithLearnedModel([0,0,0,0,0,0,0,0,0]) !== null; }
  catch(e){ return false; }
}

// Throttle so it doesn't flicker between expressions every frame —
// requires holding roughly the same detected expression for ~5 frames
// (about 80-150ms depending on your camera's frame rate) before firing.
let lastWebcamKey = null;
let webcamStableFrames = 0;

function triggerFromWebcam(key){
  if(key === lastWebcamKey){
    webcamStableFrames++;
  } else {
    lastWebcamKey = key;
    webcamStableFrames = 0;
  }
  if(webcamStableFrames === 5){
    // applyExpression() is defined in expression-engine.html's own
    // inline <script> block — since both scripts run in the same page,
    // this works with no extra wiring needed.
    if(typeof applyExpression === 'function'){
      applyExpression(key, 'webcam');
    } else {
      console.warn('applyExpression() not found — is face-capture.js loaded after the main inline script?');
    }
  }
}

// ---- One-shot "Capture & Send": deliberately snapshot THIS instant and
// react to it immediately — no throttling needed, since a single click is
// already an unambiguous, deliberate action (unlike the continuous loop,
// which needs stability-checking to avoid flickering between guesses).
// This click is also a genuine user gesture, so any speech triggered by it
// is naturally allowed — no unlock trick needed for this path specifically.
const captureBtn = document.getElementById('webcam-capture-btn');
captureBtn.addEventListener('click', ()=>{
  if(!webcamStream || !faceLandmarker){
    statusEl.textContent = 'Camera isn\'t ready yet — enable it first.';
    return;
  }
  if(!latestBlendshapeCategories){
    statusEl.textContent = 'No face detected right now — try again with better lighting/framing.';
    return;
  }
  const key = classifyBlendshapes(latestBlendshapeCategories);
  applyExpression(key, 'webcam-capture');
  statusEl.textContent = `Captured: ${key}`;
});