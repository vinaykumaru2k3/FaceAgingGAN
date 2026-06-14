document.addEventListener('DOMContentLoaded', () => {
    let currentMode = 'sketch-to-face';
    let selectedFile = null;

    const navLinks     = document.querySelectorAll('.nav-links a');
    const modeTitle    = document.getElementById('mode-title');
    const modeDesc     = document.getElementById('mode-desc');
    const headerBadge  = document.getElementById('header-badge');
    const ageSettings  = document.getElementById('age-settings');

    const sourceSlider = document.getElementById('source-age');
    const targetSlider = document.getElementById('target-age');
    const sourceVal    = document.getElementById('source-age-val');
    const targetVal    = document.getElementById('target-age-val');

    const dropZone     = document.getElementById('drop-zone');
    const fileInput    = document.getElementById('file-input');
    const uploadHint   = document.getElementById('upload-hint');
    const inputPreviewContainer = document.getElementById('input-preview-container');
    const inputPreview = document.getElementById('input-preview');
    const clearBtn     = document.getElementById('clear-btn');

    const generateBtn  = document.getElementById('generate-btn');
    const generateLabel = document.getElementById('generate-label');
    const downloadBtn  = document.getElementById('download-btn');

    const emptyState   = document.getElementById('empty-state');
    const loadingState = document.getElementById('loading-state');
    const loadingText  = document.getElementById('loading-text');
    const outputPreview = document.getElementById('output-preview');

    const config = {
        'sketch-to-face': {
            title: 'Step 1 — Sketch to Face',
            desc:  'Upload a hand-drawn composite sketch to reconstruct a photorealistic portrait.',
            badge: '<i data-lucide="pen-tool"></i> Sketch Reconstruction',
            hint:  'Upload a face sketch or police composite drawing',
            generateLabel: 'Reconstruct Face',
            showSettings: false,
            endpoint: '/api/sketch-to-face'
        },
        'age-progression': {
            title: 'Step 2 — Age Progression',
            desc:  'Upload the reconstructed photo (or any face image) and project it to a target age.',
            badge: '<i data-lucide="clock"></i> Age Progression',
            hint:  'Upload a face photo to age-progress',
            generateLabel: 'Age-Progress',
            showSettings: true,
            endpoint: '/api/age-progression'
        }
    };

    // ── Navigation ────────────────────────────────────────────
    navLinks.forEach(link => {
        link.addEventListener('click', e => {
            e.preventDefault();
            navLinks.forEach(l => l.classList.remove('active'));
            link.classList.add('active');
            currentMode = link.dataset.tab;

            const cfg = config[currentMode];
            modeTitle.textContent   = cfg.title;
            modeDesc.textContent    = cfg.desc;
            uploadHint.textContent  = cfg.hint;
            generateLabel.textContent = cfg.generateLabel;
            ageSettings.style.display = cfg.showSettings ? 'block' : 'none';
            
            // Update badge (re-render icon)
            headerBadge.innerHTML = cfg.badge;
            lucide.createIcons();

            resetOutput();
            // Don't reset the input – user can keep their file
        });
    });

    // ── Sliders ───────────────────────────────────────────────
    sourceSlider.addEventListener('input', e => { sourceVal.textContent = e.target.value; });
    targetSlider.addEventListener('input', e => { targetVal.textContent = e.target.value; });

    // ── Upload / Drop ─────────────────────────────────────────
    dropZone.addEventListener('click', () => fileInput.click());

    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(evt =>
        dropZone.addEventListener(evt, e => { e.preventDefault(); e.stopPropagation(); })
    );
    ['dragenter', 'dragover'].forEach(evt =>
        dropZone.addEventListener(evt, () => dropZone.classList.add('drag-over'))
    );
    ['dragleave', 'drop'].forEach(evt =>
        dropZone.addEventListener(evt, () => dropZone.classList.remove('drag-over'))
    );
    dropZone.addEventListener('drop', e => handleFiles(e.dataTransfer.files));
    fileInput.addEventListener('change', function () { handleFiles(this.files); });

    function handleFiles(files) {
        if (!files || files.length === 0) return;
        const file = files[0];
        if (!file.type.startsWith('image/')) { alert('Please upload an image file.'); return; }

        selectedFile = file;
        const reader = new FileReader();
        reader.onload = e => {
            inputPreview.src = e.target.result;
            dropZone.style.display = 'none';
            inputPreviewContainer.style.display = 'flex';
            clearBtn.style.display = 'inline-flex';
            generateBtn.disabled = false;
            resetOutput();
        };
        reader.readAsDataURL(file);
    }

    clearBtn.addEventListener('click', () => {
        selectedFile = null;
        fileInput.value = '';
        inputPreview.src = '';
        dropZone.style.display = 'flex';
        inputPreviewContainer.style.display = 'none';
        clearBtn.style.display = 'none';
        generateBtn.disabled = true;
        resetOutput();
    });

    function resetOutput() {
        emptyState.style.display  = 'flex';
        loadingState.style.display = 'none';
        outputPreview.style.display = 'none';
        downloadBtn.style.display   = 'none';
        outputPreview.src = '';
    }

    // ── Generate ──────────────────────────────────────────────
    generateBtn.addEventListener('click', async () => {
        if (!selectedFile) return;

        generateBtn.disabled = true;
        emptyState.style.display    = 'none';
        outputPreview.style.display = 'none';
        downloadBtn.style.display   = 'none';
        loadingState.style.display  = 'flex';

        const cfg = config[currentMode];
        if (currentMode === 'age-progression') {
            loadingText.textContent = `Aging face to ${targetSlider.value} years…`;
        } else {
            loadingText.textContent = 'Reconstructing photorealistic face…';
        }

        const formData = new FormData();
        formData.append('image', selectedFile);

        if (currentMode === 'age-progression') {
            formData.append('source_age', sourceSlider.value);
            formData.append('target_age',  targetSlider.value);
        }

        try {
            const resp = await fetch(cfg.endpoint, { method: 'POST', body: formData });
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

            const blob = await resp.blob();
            const url  = URL.createObjectURL(blob);

            outputPreview.onload = () => {
                loadingState.style.display  = 'none';
                outputPreview.style.display = 'block';
                downloadBtn.style.display   = 'inline-flex';
                downloadBtn.dataset.url     = url;
            };
            outputPreview.src = url;

        } catch (err) {
            console.error(err);
            alert(`Inference failed: ${err.message}. Please try again.`);
            resetOutput();
        } finally {
            generateBtn.disabled = false;
        }
    });

    // ── Download ──────────────────────────────────────────────
    window.downloadResult = function () {
        const url = downloadBtn.dataset.url;
        if (!url) return;
        const a = document.createElement('a');
        a.href = url;
        a.download = `forensicai_${currentMode}_result.jpg`;
        a.click();
    };
});
