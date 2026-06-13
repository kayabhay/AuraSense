const uploadForm = document.getElementById('upload-form');
const imageInput = document.getElementById('image-input');
const dropArea = document.getElementById('drop-area');
const fileInfoText = document.getElementById('file-info-text');
const video = document.getElementById('video');
const captureBtn = document.getElementById('capture-btn');
const detectCamBtn = document.getElementById('detect-cam-btn');
const canvas = document.getElementById('canvas');
const outputImage = document.getElementById('output-image');
const info = document.getElementById('info');
const placeholderBox = document.getElementById('placeholder-box');
const resultContentBox = document.getElementById('result-content-box');
const webcamStatus = document.getElementById('webcam-status');

// Trigger hidden file input when clicking drag-and-drop area
dropArea.addEventListener('click', () => {
  imageInput.click();
});

// Drag over and drag enter highlights
['dragenter', 'dragover'].forEach(eventName => {
  dropArea.addEventListener(eventName, (e) => {
    e.preventDefault();
    dropArea.classList.add('dragover');
  }, false);
});

// Drag leave and drop clear highlight
['dragleave', 'drop'].forEach(eventName => {
  dropArea.addEventListener(eventName, (e) => {
    e.preventDefault();
    dropArea.classList.remove('dragover');
  }, false);
});

// Capture dropped files
dropArea.addEventListener('drop', (e) => {
  const dt = e.dataTransfer;
  const files = dt.files;
  if (files.length > 0) {
    imageInput.files = files;
    updateFileInputLabel();
  }
});

imageInput.addEventListener('change', () => {
  updateFileInputLabel();
});

/**
 * Updates UI file indicator name
 */
function updateFileInputLabel() {
  if (imageInput.files && imageInput.files.length > 0) {
    fileInfoText.textContent = `Selected: ${imageInput.files[0].name}`;
  } else {
    fileInfoText.textContent = "No file selected";
  }
}

/**
 * Sends a POST request with JSON payload.
 */
async function postJson(url, body) {
  const resp = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });

  if (!resp.ok) {
    const error = await resp.json();
    throw new Error(error.detail || 'Request failed');
  }

  return resp.json();
}

/**
 * Sends a POST request with Form Data payload (for file uploads).
 */
async function postFormData(url, formData) {
  const resp = await fetch(url, { method: 'POST', body: formData });
  if (!resp.ok) {
    const error = await resp.json();
    throw new Error(error.detail || 'Upload failed');
  }
  return resp.json();
}

/**
 * Render detection metrics bars dynamically in the results pane.
 */
function showResult(result) {
  placeholderBox.style.display = 'none';
  resultContentBox.style.display = 'block';

  outputImage.src = result.image_data;

  if (!result.detections || result.detections.length === 0) {
    info.innerHTML = `
      <div class="result-placeholder">
        <div class="placeholder-icon">😐</div>
        <p>No faces or emotions were detected in the frame. Please try another angle or adjust lighting.</p>
      </div>
    `;
    return;
  }

  const cards = result.detections.map(d => {
    const confidencePct = (d.confidence * 100).toFixed(1);
    const emotionLower = d.label.toLowerCase();
    
    // Fallback classification checks for color styling
    let colorClass = 'neutral';
    if (['happy', 'sad', 'angry', 'surprise', 'fear', 'disgust', 'neutral'].includes(emotionLower)) {
      colorClass = emotionLower;
    }

    return `
      <div class="emotion-item">
        <div class="emotion-header">
          <span class="emotion-label">${d.label}</span>
          <span class="emotion-value">${confidencePct}%</span>
        </div>
        <div class="emotion-bar-bg">
          <div class="emotion-bar fill-${colorClass}" style="width: ${confidencePct}%"></div>
        </div>
      </div>
    `;
  });

  info.innerHTML = '<div class="emotions-container">' + cards.join('') + '</div>';
}

// Intercept form submissions
uploadForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!imageInput.files || imageInput.files.length === 0) return;

  const formData = new FormData();
  formData.append('file', imageInput.files[0]);

  try {
    placeholderBox.style.display = 'none';
    resultContentBox.style.display = 'none';
    fileInfoText.textContent = 'Analyzing image...';
    
    const result = await postFormData('/detect/image', formData);
    showResult(result);
    updateFileInputLabel();
  } catch (error) {
    fileInfoText.textContent = 'Error: ' + error.message;
  }
});

// Capture webcam frame
captureBtn.addEventListener('click', () => {
  const context = canvas.getContext('2d');
  context.drawImage(video, 0, 0, canvas.width, canvas.height);
  detectCamBtn.disabled = false;
  webcamStatus.textContent = 'Frame Captured!';
  webcamStatus.style.color = '#8b5cf6';
});

// Send captured webcam frame
detectCamBtn.addEventListener('click', async () => {
  const dataUrl = canvas.toDataURL('image/jpeg');

  try {
    webcamStatus.textContent = 'Analyzing frame...';
    const result = await postJson('/detect/webcam', { image: dataUrl });
    showResult(result);
    webcamStatus.textContent = 'Webcam Ready';
    webcamStatus.style.color = '';
  } catch (error) {
    webcamStatus.textContent = 'Error: ' + error.message;
    webcamStatus.style.color = '#ef4444';
  }
});

/**
 * Accesses user webcam interface and streams video.
 */
async function startWebcam() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    video.srcObject = stream;
    webcamStatus.textContent = 'Webcam Active';
  } catch (error) {
    webcamStatus.textContent = 'Webcam Offline';
    webcamStatus.style.color = '#ef4444';
    captureBtn.disabled = true;
  }
}

startWebcam();
