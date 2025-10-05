let selectedFile = null;
let currentJobId = null;
let statusCheckInterval = null;

// DOM Elements
const uploadBox = document.getElementById('uploadBox');
const videoInput = document.getElementById('videoInput');
const uploadBtn = document.getElementById('uploadBtn');
const uploadSection = document.getElementById('uploadSection');
const processingSection = document.getElementById('processingSection');
const downloadSection = document.getElementById('downloadSection');
const errorSection = document.getElementById('errorSection');
const statusText = document.getElementById('statusText');
const progressFill = document.getElementById('progressFill');
const progressText = document.getElementById('progressText');
const downloadBtn = document.getElementById('downloadBtn');
const downloadJsonBtn = document.getElementById('downloadJsonBtn');
const newVideoBtn = document.getElementById('newVideoBtn');
const retryBtn = document.getElementById('retryBtn');
const errorText = document.getElementById('errorText');
const summaryStats = document.getElementById('summaryStats');

// Click to upload
uploadBox.addEventListener('click', () => {
    videoInput.click();
});

// File selection
videoInput.addEventListener('change', (e) => {
    handleFileSelect(e.target.files[0]);
});

// Drag and drop
uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadBox.classList.add('drag-over');
});

uploadBox.addEventListener('dragleave', () => {
    uploadBox.classList.remove('drag-over');
});

uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadBox.classList.remove('drag-over');
    handleFileSelect(e.dataTransfer.files[0]);
});

function handleFileSelect(file) {
    if (!file) return;
    
    const allowedTypes = ['video/mp4', 'video/avi', 'video/quicktime', 'video/x-matroska'];
    const maxSize = 500 * 1024 * 1024; // 500MB
    
    if (!allowedTypes.includes(file.type)) {
        alert('Invalid file type. Please upload MP4, AVI, MOV, or MKV files.');
        return;
    }
    
    if (file.size > maxSize) {
        alert('File too large. Maximum size is 500MB.');
        return;
    }
    
    selectedFile = file;
    uploadBtn.disabled = false;
    
    // Update upload box text
    const uploadContent = uploadBox.querySelector('.upload-content h3');
    uploadContent.textContent = `Selected: ${file.name}`;
    uploadBox.style.borderColor = '#4CAF50';
    uploadBox.style.background = '#f0fff0';
}

// Upload button click
uploadBtn.addEventListener('click', async () => {
    if (!selectedFile) return;
    
    // Show processing section
    uploadSection.classList.add('hidden');
    processingSection.classList.remove('hidden');
    
    // Create form data
    const formData = new FormData();
    formData.append('video', selectedFile);
    
    try {
        statusText.textContent = 'Uploading video...';
        progressFill.style.width = '0%';
        progressText.textContent = '0%';
        
        // Upload video
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            throw new Error('Upload failed');
        }
        
        const data = await response.json();
        currentJobId = data.job_id;
        
        statusText.textContent = 'Processing video with ByteTrack...';
        
        // Start checking status
        checkStatus();
        
    } catch (error) {
        console.error('Error:', error);
        showError('Failed to upload video. Please try again.');
    }
});

async function checkStatus() {
    if (!currentJobId) return;
    
    try {
        const response = await fetch(`/status/${currentJobId}`);
        
        if (!response.ok) {
            throw new Error('Status check failed');
        }
        
        const data = await response.json();
        
        if (data.status === 'processing' || data.status === 'queued') {
            const progress = data.progress || 0;
            progressFill.style.width = `${progress}%`;
            progressText.textContent = `${progress}%`;
            
            // Check again after 1 second
            setTimeout(checkStatus, 1000);
            
        } else if (data.status === 'completed') {
            progressFill.style.width = '100%';
            progressText.textContent = '100%';
            
            // Display tracking summary
            displaySummary(data.summary);
            
            // Show download section
            setTimeout(() => {
                processingSection.classList.add('hidden');
                downloadSection.classList.remove('hidden');
            }, 500);
            
        } else if (data.status === 'error') {
            showError(data.message || 'An error occurred during processing.');
        }
        
    } catch (error) {
        console.error('Error checking status:', error);
        showError('Lost connection to server. Please refresh the page.');
    }
}

function displaySummary(summary) {
    if (!summary) {
        summaryStats.innerHTML = '<p>No tracking data available.</p>';
        return;
    }
    
    let html = '<div class="stats-grid">';
    
    html += `<div class="stat-item">
        <div class="stat-value">${summary.total_detections || 0}</div>
        <div class="stat-label">Total Detections</div>
    </div>`;
    
    html += `<div class="stat-item">
        <div class="stat-value">${summary.unique_tracked_objects || 0}</div>
        <div class="stat-label">Unique Tracked Objects</div>
    </div>`;
    
    if (summary.tracks_by_class) {
        for (const [className, count] of Object.entries(summary.tracks_by_class)) {
            html += `<div class="stat-item">
                <div class="stat-value">${count}</div>
                <div class="stat-label">${className.charAt(0).toUpperCase() + className.slice(1)}s Tracked</div>
            </div>`;
        }
    }
    
    html += '</div>';
    summaryStats.innerHTML = html;
}

downloadBtn.addEventListener('click', async () => {
    if (!currentJobId) return;
    
    try {
        downloadBtn.disabled = true;
        downloadBtn.textContent = '⏳ Downloading...';
        
        // Download file
        const response = await fetch(`/download/${currentJobId}`);
        
        // Check content type - if it's JSON, it's an error
        const contentType = response.headers.get('content-type');
        if (contentType && contentType.includes('application/json')) {
            const errorData = await response.json();
            throw new Error(errorData.error || 'Download failed');
        }
        
        if (!response.ok) {
            throw new Error(`Download failed with status: ${response.status}`);
        }
        
        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'processed_video.mp4';
        document.body.appendChild(a);
        a.click();
        window.URL.revokeObjectURL(url);
        document.body.removeChild(a);
        
        downloadBtn.disabled = false;
        downloadBtn.textContent = '📹 Download Video';
        
    } catch (error) {
        console.error('Error downloading video:', error);
        alert(`Failed to download video: ${error.message}`);
        downloadBtn.disabled = false;
        downloadBtn.textContent = '📹 Download Video';
    }
});

downloadJsonBtn.addEventListener('click', async () => {
    if (!currentJobId) return;
    
    try {
        downloadJsonBtn.disabled = true;
        downloadJsonBtn.textContent = '⏳ Downloading...';
        
        // Download JSON results file
        const response = await fetch(`/download-results/${currentJobId}`);
        
        // First check if response is ok
        if (!response.ok) {
            // Try to get error message from JSON
            try {
                const errorData = await response.json();
                throw new Error(errorData.error || 'Download failed');
            } catch (e) {
                throw new Error(`Download failed with status: ${response.status}`);
            }
        }
        
        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'tracking_results.json';
        document.body.appendChild(a);
        a.click();
        window.URL.revokeObjectURL(url);
        document.body.removeChild(a);
        
        downloadJsonBtn.disabled = false;
        downloadJsonBtn.textContent = '📄 Download Results JSON';
        
        // Note: Don't cleanup immediately - user might want to download video too
        
    } catch (error) {
        console.error('Error downloading JSON:', error);
        alert(`Failed to download results JSON: ${error.message}`);
        downloadJsonBtn.disabled = false;
        downloadJsonBtn.textContent = '📄 Download Results JSON';
    }
});

newVideoBtn.addEventListener('click', () => {
    resetApp();
});

retryBtn.addEventListener('click', () => {
    resetApp();
});

function showError(message) {
    processingSection.classList.add('hidden');
    errorSection.classList.remove('hidden');
    errorText.textContent = message;
}

async function resetApp() {
    // Cleanup server files if we have a job ID
    if (currentJobId) {
        try {
            await fetch(`/cleanup/${currentJobId}`, { method: 'DELETE' });
        } catch (error) {
            console.error('Error cleaning up files:', error);
        }
    }
    
    // Reset state
    selectedFile = null;
    currentJobId = null;
    
    // Hide all sections
    processingSection.classList.add('hidden');
    downloadSection.classList.add('hidden');
    errorSection.classList.add('hidden');
    
    // Show upload section
    uploadSection.classList.remove('hidden');
    
    // Reset upload box
    const uploadContent = uploadBox.querySelector('.upload-content h3');
    uploadContent.textContent = 'Drop video here or click to upload';
    uploadBox.style.borderColor = '#ddd';
    uploadBox.style.background = '#fafafa';
    
    // Reset upload button
    uploadBtn.disabled = true;
    
    // Reset file input
    videoInput.value = '';
}
