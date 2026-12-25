(function () {

  function reportClientError(message, source = '', line = 0) {
    try {
      fetch('/api/client-error', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: String(message || 'Unknown error'),
          source: String(source || ''),
          line: Number(line || 0),
          user_agent: navigator.userAgent || '',
        }),
      }).catch(() => {});
    } catch (_) {}
  }

  window.addEventListener('error', (event) => {
    reportClientError(event.message, event.filename, event.lineno);
  });

  window.addEventListener('unhandledrejection', (event) => {
    const reason = event.reason && event.reason.message ? event.reason.message : String(event.reason);
    reportClientError(`Unhandled Promise Rejection: ${reason}`);
  });


  const EMOTION_META = {
    Happy:     { icon: 'sentiment_very_satisfied', bg: 'bg-pastel-apricot' },
    Neutral:   { icon: 'sentiment_neutral',        bg: 'bg-pastel-sage' },
    Surprised: { icon: 'sentiment_excited',        bg: 'bg-pastel-butter' },
    Sad:       { icon: 'sentiment_dissatisfied',   bg: 'bg-pastel-mist' },
    Angry:     { icon: 'mood_bad',                 bg: 'bg-pastel-blush' },
    Fearful:   { icon: 'sentiment_stressed',       bg: 'bg-pastel-lilac' },
    Disgust:   { icon: 'sick',                     bg: 'bg-pastel-taupe' },
  };

  const ALLOWED_AUDIO_EXTENSIONS = new Set([
    '.wav', '.mp3', '.m4a', '.aac', '.ogg', '.opus',
    '.flac', '.webm', '.mp4', '.wma', '.aiff', '.aif', '.caf', '.amr',
  ]);

  const views = {
    input: document.getElementById('view-input'),
    recording: document.getElementById('view-recording'),
    processing: document.getElementById('view-processing'),
    results: document.getElementById('view-results'),
    history: document.getElementById('view-history'),
  };

  const btnNavHistory = document.getElementById('btn-nav-history');
  const btnNavInput = document.getElementById('btn-nav-input');
  const errorBanner = document.getElementById('global-error-banner');
  const errorTitle = document.getElementById('global-error-title');
  const errorText = document.getElementById('global-error-text');
  const toastBanner = document.getElementById('toast-banner');
  const toastText = document.getElementById('toast-text');
  let toastTimeout = null;

  function showError(msg, title = 'Unable to process audio') {
    errorTitle.textContent = title;
    errorText.textContent = msg;
    errorBanner.hidden = false;
  }

  function clearError() {
    errorBanner.hidden = true;
  }

  function showToast(msg) {
    toastText.textContent = msg;
    toastBanner.hidden = false;
    clearTimeout(toastTimeout);
    toastTimeout = setTimeout(() => {
      toastBanner.hidden = true;
    }, 3500);
  }

  document.getElementById('btn-dismiss-error').addEventListener('click', clearError);

  function switchView(target) {
    Object.entries(views).forEach(([key, el]) => {
      if (key === target) {
        el.hidden = false;
        el.classList.remove('animate-surface-enter');
        void el.offsetWidth;
        el.classList.add('animate-surface-enter');
      } else {
        el.hidden = true;
      }
    });
    btnNavInput.hidden = target === 'input';
    if (target !== 'results') {
      stopAudioPlayback();
      closeDetectionModal();
    }
  }

  function formatTime(sec) {
    const sTotal = Math.max(0, Math.floor(sec));
    const m = String(Math.floor(sTotal / 60)).padStart(2, '0');
    const s = String(sTotal % 60).padStart(2, '0');
    return `${m}:${s}`;
  }

\  //  FILE UPLOAD
\  const dropzone = document.getElementById('upload-dropzone');
  const fileInput = document.getElementById('audio-file-input');
  const MAX_MB = 25;

  function isSupportedAudioFile(file) {
    const name = (file.name || '').toLowerCase();
    const dotIdx = name.lastIndexOf('.');
    const ext = dotIdx !== -1 ? name.slice(dotIdx) : '';
    const mime = (file.type || '').toLowerCase();
    return ALLOWED_AUDIO_EXTENSIONS.has(ext) || mime.startsWith('audio/') || mime === 'video/mp4';
  }

  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener('change', (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    fileInput.value = '';

    if (!isSupportedAudioFile(file)) {
      showError(
        'Please select a valid audio file (WAV, MP3, M4A, AAC, OGG, OPUS, FLAC, WEBM, WMA, AIFF, or CAF).',
        'Unsupported File Type'
      );
      return;
    }
    if (file.size === 0) {
      showError('That file appears to be empty (0 bytes). Please choose another audio recording.', 'Empty File');
      return;
    }
    if (file.size > MAX_MB * 1024 * 1024) {
      showError(`That file is larger than ${MAX_MB} MB. Please trim it or choose a shorter clip.`, 'File Too Large');
      return;
    }

    submitAudioForAnalysis(file, file.name, 'Uploaded File');
  });

  // MICROPHONE RECORDER + LIVE REACTIVE WAVEFORM

  let audioCtx = null;
  let micStream = null;
  let scriptNode = null;
  let analyserNode = null;
  let pcmChunks = [];
  let recordedSampleRate = 16000;
  let isRecording = false;
  let isPaused = false;
  let recordSeconds = 0;
  let timerInterval = null;
  let waveAnimId = null;

  const activeTimerEl = document.getElementById('active-timer');
  const micStatusText = document.getElementById('mic-status-text');
  const micPingRing = document.getElementById('mic-ping-ring');
  const pauseBtn = document.getElementById('btn-pause-mic');
  const pauseIcon = document.getElementById('pause-icon');
  const pauseLabel = document.getElementById('pause-label');
  const waveBars = Array.from(document.querySelectorAll('.wave-bar'));

  function animateWaveBars() {
    if (!isRecording || !analyserNode) return;
    const data = new Uint8Array(analyserNode.frequencyBinCount);
    analyserNode.getByteFrequencyData(data);

    waveBars.forEach((bar, idx) => {
      if (isPaused) {
        bar.style.transform = 'scaleY(0.25)';
        return;
      }
      const val = data[idx * 3] || 0;
      const scale = Math.max(0.28, Math.min(1.25, val / 150));
      bar.style.transform = `scaleY(${scale.toFixed(2)})`;
    });
    waveAnimId = requestAnimationFrame(animateWaveBars);
  }

  async function startMicrophoneRecording() {
    clearError();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError('Your browser does not support microphone recording. Try uploading an audio file instead.', 'Microphone Unavailable');
      return;
    }

    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      recordedSampleRate = audioCtx.sampleRate;

      const source = audioCtx.createMediaStreamSource(micStream);
      analyserNode = audioCtx.createAnalyser();
      analyserNode.fftSize = 64;

      scriptNode = audioCtx.createScriptProcessor(4096, 1, 1);
      pcmChunks = [];

      scriptNode.onaudioprocess = (event) => {
        if (!isRecording || isPaused) return;
        const input = event.inputBuffer.getChannelData(0);
        pcmChunks.push(new Float32Array(input));
      };

      source.connect(analyserNode);
      analyserNode.connect(scriptNode);
      scriptNode.connect(audioCtx.destination);

      isRecording = true;
      isPaused = false;
      recordSeconds = 0;
      activeTimerEl.textContent = '00:00';
      micStatusText.textContent = 'Recording Live';
      micPingRing.hidden = false;
      pauseIcon.textContent = 'pause';
      pauseLabel.textContent = 'Pause';
      waveBars.forEach((b) => b.classList.remove('wave-bar-idle'));

      switchView('recording');

      timerInterval = setInterval(() => {
        if (!isPaused) {
          recordSeconds += 1;
          activeTimerEl.textContent = formatTime(recordSeconds);
        }
      }, 1000);

      animateWaveBars();
    } catch (err) {
      showError(
        'We could not access your microphone. Click the lock/camera icon in your browser address bar to allow microphone access, then try again.',
        'Microphone Permission Needed'
      );
    }
  }

  function cleanupMicrophone() {
    isRecording = false;
    clearInterval(timerInterval);
    if (waveAnimId) cancelAnimationFrame(waveAnimId);
    if (scriptNode) {
      scriptNode.disconnect();
      scriptNode = null;
    }
    if (micStream) {
      micStream.getTracks().forEach((t) => t.stop());
      micStream = null;
    }
    if (audioCtx) {
      audioCtx.close();
      audioCtx = null;
    }
  }

  function encodeWavBlob(chunks, sampleRate) {
    const totalLength = chunks.reduce((acc, c) => acc + c.length, 0);
    const buffer = new ArrayBuffer(44 + totalLength * 2);
    const view = new DataView(buffer);

    const writeString = (offset, str) => {
      for (let i = 0; i < str.length; i++) {
        view.setUint8(offset + i, str.charCodeAt(i));
      }
    };

    writeString(0, 'RIFF');
    view.setUint32(4, 36 + totalLength * 2, true);
    writeString(8, 'WAVE');
    writeString(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(36, 'data');
    view.setUint32(40, totalLength * 2, true);

    let offset = 44;
    for (const chunk of chunks) {
      for (let i = 0; i < chunk.length; i++) {
        const s = Math.max(-1, Math.min(1, chunk[i]));
        view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
        offset += 2;
      }
    }
    return new Blob([buffer], { type: 'audio/wav' });
  }

  document.getElementById('btn-start-recording').addEventListener('click', startMicrophoneRecording);

  pauseBtn.addEventListener('click', () => {
    isPaused = !isPaused;
    pauseIcon.textContent = isPaused ? 'play_arrow' : 'pause';
    pauseLabel.textContent = isPaused ? 'Resume' : 'Pause';
    micStatusText.textContent = isPaused ? 'Recording Paused' : 'Recording Live';
    micPingRing.hidden = isPaused;
  });

  document.getElementById('btn-cancel-mic').addEventListener('click', () => {
    cleanupMicrophone();
    switchView('input');
    showToast('Recording discarded.');
  });

  document.getElementById('btn-stop-analyze').addEventListener('click', () => {
    const chunksCopy = [...pcmChunks];
    const srCopy = recordedSampleRate;
    const durLabel = formatTime(Math.max(1, recordSeconds)).replace(':', 'm');
    cleanupMicrophone();

    if (chunksCopy.length === 0) {
      switchView('input');
      showError('No audio was captured. Please speak for at least 1 second before stopping.', 'Recording Too Short');
      return;
    }

    const wavBlob = encodeWavBlob(chunksCopy, srCopy);
    const filename = `mic_recording_${durLabel}s.wav`;
    submitAudioForAnalysis(wavBlob, filename, 'Microphone');
  });

  // LOADING STATES & POST /predict API CALL
  function setProcessingStage(pct, stepIndex) {
    document.getElementById('upload-pct-badge').textContent = `${pct}% Complete`;
    document.getElementById('processing-bar').style.width = `${pct}%`;

    const steps = [
      { badge: 'step1-badge', icon: 'step1-icon', desc: 'step1-desc', defaultIcon: 'graphic_eq', activeText: 'Cleaning noise & trimming...', doneText: 'Completed' },
      { badge: 'step2-badge', icon: 'step2-icon', desc: 'step2-desc', defaultIcon: 'equalizer', activeText: 'Extracting 128 Mel bands...', doneText: 'Completed' },
      { badge: 'step3-badge', icon: 'step3-icon', desc: 'step3-desc', defaultIcon: 'psychology', activeText: 'Detecting emotion...', doneText: 'Completed' },
    ];

    steps.forEach((s, idx) => {
      const badgeEl = document.getElementById(s.badge);
      const iconEl = document.getElementById(s.icon);
      const descEl = document.getElementById(s.desc);

      if (idx < stepIndex) {
        badgeEl.className = 'animate-pop-in w-8 h-8 rounded-full bg-pastel-sage flex items-center justify-center text-light-primary shrink-0';
        iconEl.textContent = 'check';
        descEl.textContent = s.doneText;
      } else if (idx === stepIndex) {
        badgeEl.className = 'w-8 h-8 rounded-full bg-pastel-apricot flex items-center justify-center text-light-primary shrink-0 animate-pulse';
        iconEl.textContent = s.defaultIcon;
        descEl.textContent = s.activeText;
      } else {
        badgeEl.className = 'w-8 h-8 rounded-full bg-light-surface-container-high flex items-center justify-center text-light-on-surface-variant shrink-0';
        iconEl.textContent = s.defaultIcon;
      }
    });
  }

  async function submitAudioForAnalysis(audioBlob, filename, sourceType) {
    clearError();
    document.getElementById('processing-filename').textContent = filename;
    document.getElementById('processing-file-meta').textContent = 'Emotion detection';

    setProcessingStage(25, 0);
    switchView('processing');

    const stepTimer1 = setTimeout(() => setProcessingStage(58, 1), 450);
    const stepTimer2 = setTimeout(() => setProcessingStage(85, 2), 950);

    try {
      const formData = new FormData();
      formData.append('file', audioBlob, filename);

      const response = await fetch('/predict', {
        method: 'POST',
        body: formData,
      });

      clearTimeout(stepTimer1);
      clearTimeout(stepTimer2);

      let data = {};
      try {
        data = await response.json();
      } catch (_) {}

      if (!response.ok) {
        const title = response.status === 429 ? 'Rate Limit Reached' : 'Audio Analysis Failed';
        throw Object.assign(new Error(data.detail || 'The server could not analyze this audio file.'), { title });
      }

      setProcessingStage(100, 3);

      const audioUrl = URL.createObjectURL(audioBlob);
      const resultRecord = {
        id: Date.now(),
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        sourceType,
        filename: data.metadata.filename || filename,
        durationSec: data.metadata.duration_sec || 1,
        snrDb: data.metadata.snr_db,
        musicProbability: data.metadata.music_probability || 0,
        cleaningSteps: data.metadata.cleaning_steps || [],
        predictedEmotion: data.predicted_emotion,
        confidenceScores: data.confidence_scores,
        spectrogramBase64: data.features.mel_spectrogram_base64,
        audioUrl,
      };

      saveToHistory(resultRecord);
      setTimeout(() => renderResults(resultRecord), 320);
    } catch (err) {
      clearTimeout(stepTimer1);
      clearTimeout(stepTimer2);
      switchView('input');
      if (err instanceof TypeError) {
        showError(
          'Cannot connect to the Python backend server. Make sure "uvicorn server:app --reload" is running in your terminal.',
          'Server Offline'
        );
      } else {
        showError(err.message || 'Something went wrong while analyzing your audio.', err.title || 'Analysis Error');
      }
    }
  }

  // 
  // RESULTS RENDERING, PLAYBACK, DIALOGUE BOX & DELETE
  let activeRecordId = null;
  const audioPlayer = document.getElementById('real-audio-player');
  const playBtn = document.getElementById('btn-play-toggle');
  const playIcon = document.getElementById('play-icon');
  const playbackTrack = document.getElementById('playback-track');
  const playbackProgress = document.getElementById('playback-progress');
  const audioTimecode = document.getElementById('audio-timecode');

  // Pop-up Dialogue Box elements
  const detectionModal = document.getElementById('detection-modal');
  const detectionModalIconWrap = document.getElementById('detection-modal-icon-wrap');
  const detectionModalIcon = document.getElementById('detection-modal-icon');
  const detectionModalTitle = document.getElementById('detection-modal-title');
  const detectionModalSubtitle = document.getElementById('detection-modal-subtitle');
  const detectionStatusPill = document.getElementById('detection-status-pill');

  function openDetectionModal(type) {
    if (type === 'music') {
      detectionModalIconWrap.className = 'w-16 h-16 rounded-full bg-pastel-lilac flex items-center justify-center text-light-primary';
      detectionModalIcon.textContent = 'music_note';
      detectionModalTitle.textContent = 'Background music detected';
      detectionModalSubtitle.textContent = 'Background music was separated from the voice before detecting emotion.';
      detectionStatusPill.textContent = 'Background music detected';
      detectionStatusPill.hidden = false;
      detectionModal.hidden = false;
    } else if (type === 'noise') {
      detectionModalIconWrap.className = 'w-16 h-16 rounded-full bg-pastel-butter flex items-center justify-center text-light-primary';
      detectionModalIcon.textContent = 'graphic_eq';
      detectionModalTitle.textContent = 'Background noise detected';
      detectionModalSubtitle.textContent = 'Background noise was reduced before detecting emotion.';
      detectionStatusPill.textContent = 'Background noise detected';
      detectionStatusPill.hidden = false;
      detectionModal.hidden = false;
    } else {
      detectionStatusPill.hidden = true;
      detectionModal.hidden = true;
    }
  }

  function closeDetectionModal() {
    detectionModal.hidden = true;
  }

  document.getElementById('btn-close-detection-modal').addEventListener('click', closeDetectionModal);
  detectionModal.addEventListener('click', (e) => {
    if (e.target === detectionModal) closeDetectionModal();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && !detectionModal.hidden) closeDetectionModal();
  });

  function stopAudioPlayback() {
    audioPlayer.pause();
    audioPlayer.currentTime = 0;
    playIcon.textContent = 'play_arrow';
    playbackProgress.style.width = '0%';
  }

  playBtn.addEventListener('click', () => {
    if (!audioPlayer.src) return;
    if (audioPlayer.paused) {
      audioPlayer.play().catch(() => {
        showToast('Preview playback is limited for this format in your browser, but emotion analysis succeeded.');
      });
      playIcon.textContent = 'pause';
    } else {
      audioPlayer.pause();
      playIcon.textContent = 'play_arrow';
    }
  });

  audioPlayer.addEventListener('timeupdate', () => {
    const dur = audioPlayer.duration || 1;
    const cur = audioPlayer.currentTime || 0;
    const pct = Math.min(100, (cur / dur) * 100);
    playbackProgress.style.width = `${pct.toFixed(1)}%`;
    audioTimecode.textContent = `${formatTime(cur)} / ${formatTime(dur)}`;
  });

  audioPlayer.addEventListener('ended', () => {
    playIcon.textContent = 'play_arrow';
    playbackProgress.style.width = '0%';
  });

  playbackTrack.addEventListener('click', (e) => {
    if (!audioPlayer.duration) return;
    const rect = playbackTrack.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    audioPlayer.currentTime = ratio * audioPlayer.duration;
  });

  // Delete Audio Button Handler
  document.getElementById('btn-delete-audio').addEventListener('click', () => {
    stopAudioPlayback();
    audioPlayer.removeAttribute('src');
    audioPlayer.load();
    closeDetectionModal();
    detectionStatusPill.hidden = true;

    if (activeRecordId !== null) {
      const idx = sessionHistory.findIndex((item) => item.id === activeRecordId);
      if (idx !== -1) {
        if (sessionHistory[idx].audioUrl) {
          URL.revokeObjectURL(sessionHistory[idx].audioUrl);
        }
        sessionHistory.splice(idx, 1);
        updateHistoryUI();
      }
      activeRecordId = null;
    }

    document.getElementById('spectrogram-img').src = '';
    switchView('input');
    showToast('Audio deleted.');
  });

  function renderResults(record) {
    activeRecordId = record.id;
    switchView('results');

    document.getElementById('audio-filename').textContent = record.filename;
    audioTimecode.textContent = `00:00 / ${formatTime(record.durationSec)}`;

    // Determine whether background music or background noise was detected
    const steps = Array.isArray(record.cleaningSteps) ? record.cleaningSteps : [];
    const hasMusic = steps.includes('music_removed') || (record.musicProbability || 0) >= 0.15;
    const hasNoise = steps.includes('denoised') || (typeof record.snrDb === 'number' && record.snrDb < 20.0);

    if (hasMusic) {
      openDetectionModal('music');
    } else if (hasNoise) {
      openDetectionModal('noise');
    } else {
      openDetectionModal('none');
    }

    if (record.audioUrl) {
      audioPlayer.src = record.audioUrl;
    } else {
      audioPlayer.removeAttribute('src');
    }

    // Skeleton -> Fade in Spectrogram image
    const specSkeleton = document.getElementById('spectrogram-skeleton');
    const specImg = document.getElementById('spectrogram-img');
    specSkeleton.hidden = false;
    specImg.classList.add('hidden', 'opacity-0');
    specImg.onload = () => {
      specSkeleton.hidden = true;
      specImg.classList.remove('hidden');
      requestAnimationFrame(() => specImg.classList.remove('opacity-0'));
    };
    specImg.src = `data:image/png;base64,${record.spectrogramBase64}`;

    // Skeleton + Buffer ring -> Result reveal
    const bufferEl = document.getElementById('predicted-buffer');
    const resultEl = document.getElementById('predicted-result');
    const badgeTextEl = document.getElementById('predicted-badge-text');
    const iconWrap = document.getElementById('predicted-icon-wrap');
    const iconEl = document.getElementById('predicted-icon');
    const emotionNameEl = document.getElementById('predicted-emotion-name');
    const confidenceEl = document.getElementById('predicted-confidence');

    const bars = Array.from(document.querySelectorAll('.emotion-bar-fill'));
    const vals = Array.from(document.querySelectorAll('.emotion-bar-val'));

    bufferEl.hidden = false;
    resultEl.hidden = true;
    badgeTextEl.textContent = 'Analyzing';
    bars.forEach((b) => { b.style.width = '0%'; });
    vals.forEach((v) => { v.textContent = '0.0%'; });

    setTimeout(() => {
      bufferEl.hidden = true;
      resultEl.hidden = false;
      badgeTextEl.textContent = 'Top Match';

      const meta = EMOTION_META[record.predictedEmotion] || EMOTION_META.Neutral;
      iconWrap.className = `animate-pop-in w-24 h-24 rounded-full ${meta.bg} flex items-center justify-center text-light-primary`;
      iconEl.textContent = meta.icon;
      emotionNameEl.textContent = record.predictedEmotion;

      const topPct = (record.confidenceScores[record.predictedEmotion] || 0) * 100;
      const duration = 850;
      const start = performance.now();

      function animateBars(now) {
        const t = Math.min(1, (now - start) / duration);
        const eased = 1 - Math.pow(1 - t, 3);

        confidenceEl.textContent = `${(topPct * eased).toFixed(1)}% confidence`;

        bars.forEach((bar) => {
          const emo = bar.dataset.emotion;
          const pct = (record.confidenceScores[emo] || 0) * 100;
          bar.style.width = `${(pct * eased).toFixed(2)}%`;
        });

        vals.forEach((valEl) => {
          const emo = valEl.dataset.emotion;
          const pct = (record.confidenceScores[emo] || 0) * 100;
          valEl.textContent = `${(pct * eased).toFixed(1)}%`;
          valEl.className = emo === record.predictedEmotion
            ? 'emotion-bar-val col-span-2 text-right font-mono text-mono-md tabular-nums text-light-on-surface font-semibold'
            : 'emotion-bar-val col-span-2 text-right font-mono text-mono-md tabular-nums text-light-on-surface-variant';
        });

        if (t < 1) requestAnimationFrame(animateBars);
      }
      requestAnimationFrame(animateBars);
    }, 500);
  }

  // EMOTION HISTORY LOG + EMPTY STATE + ROW DELETE
  let sessionHistory = [];

  function saveToHistory(record) {
    sessionHistory.unshift(record);
    if (sessionHistory.length > 20) {
      const removed = sessionHistory.pop();
      if (removed && removed.audioUrl) URL.revokeObjectURL(removed.audioUrl);
    }
    updateHistoryUI();
  }

  function updateHistoryUI() {
    document.getElementById('history-count-badge').textContent = String(sessionHistory.length);
    document.getElementById('history-total-pill').textContent = `${sessionHistory.length} Analyses`;

    const emptyEl = document.getElementById('history-empty-state');
    const clearAllBtn = document.getElementById('btn-clear-history');
    const listEl = document.getElementById('history-list');
    listEl.innerHTML = '';

    if (sessionHistory.length === 0) {
      emptyEl.hidden = false;
      clearAllBtn.hidden = true;
      return;
    }

    emptyEl.hidden = true;
    clearAllBtn.hidden = false;

    sessionHistory.forEach((item, index) => {
      const meta = EMOTION_META[item.predictedEmotion] || EMOTION_META.Neutral;
      const pct = ((item.confidenceScores[item.predictedEmotion] || 0) * 100).toFixed(1);

      const row = document.createElement('div');
      row.style.animationDelay = `${index * 45}ms`;
      row.className = 'animate-surface-enter bg-light-surface-container-low border border-light-outline-variant rounded p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 hover:border-light-primary/60 transition-colors';
      row.innerHTML = `
        <div class="flex items-center gap-3 min-w-0">
          <div class="w-10 h-10 rounded-full ${meta.bg} flex items-center justify-center text-light-primary shrink-0">
            <span class="material-symbols-outlined text-[20px]" style="font-variation-settings: 'FILL' 1;">${meta.icon}</span>
          </div>
          <div class="min-w-0">
            <p class="font-title text-title-md text-light-on-surface truncate">${item.filename}</p>
            <p class="font-body text-body-sm text-light-on-surface-variant">${item.sourceType} · ${item.timestamp}</p>
          </div>
        </div>
        <div class="flex items-center justify-between sm:justify-end gap-3 shrink-0 pt-2 sm:pt-0 border-t sm:border-t-0 border-light-outline-variant/60">
          <div class="flex items-center gap-2">
            <span class="font-mono text-mono-md tabular-nums text-light-on-surface-variant">${formatTime(item.durationSec)}</span>
            <span class="px-3 py-1 rounded-full ${meta.bg} text-light-on-surface font-label text-label-sm">${item.predictedEmotion} · ${pct}%</span>
          </div>
          <div class="flex items-center gap-2">
            <button type="button" class="btn-inspect font-label text-label-sm text-light-primary hover:underline px-2 py-1">Inspect</button>
            <button type="button" title="Delete recording" aria-label="Delete recording" class="btn-row-delete inline-flex items-center justify-center w-8 h-8 rounded-full text-light-on-surface-variant hover:text-light-error hover:bg-light-error-container transition-colors">
              <span class="material-symbols-outlined text-[18px]">delete</span>
            </button>
          </div>
        </div>
      `;

      row.querySelector('.btn-inspect').addEventListener('click', () => renderResults(item));
      row.querySelector('.btn-row-delete').addEventListener('click', () => {
        if (item.audioUrl) URL.revokeObjectURL(item.audioUrl);
        sessionHistory = sessionHistory.filter((entry) => entry.id !== item.id);
        updateHistoryUI();
        showToast('Recording deleted from history.');
      });

      listEl.appendChild(row);
    });
  }

  btnNavHistory.addEventListener('click', () => switchView('history'));
  btnNavInput.addEventListener('click', () => switchView('input'));
  document.getElementById('btn-empty-start').addEventListener('click', () => switchView('input'));
  document.getElementById('brand-home-btn').addEventListener('click', () => switchView('input'));
  document.getElementById('btn-clear-history').addEventListener('click', () => {
    sessionHistory.forEach((item) => {
      if (item.audioUrl) URL.revokeObjectURL(item.audioUrl);
    });
    sessionHistory = [];
    updateHistoryUI();
    showToast('History cleared.');
  });

  if (window.location.hash === '#history') {
    switchView('history');
  }
  updateHistoryUI();
})();