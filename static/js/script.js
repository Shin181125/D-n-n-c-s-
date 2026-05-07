document.addEventListener('DOMContentLoaded', () => {
    // Elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const previewContainer = document.getElementById('preview-container');
    const imagePreview = document.getElementById('image-preview');
    const removeBtn = document.getElementById('remove-btn');
    const analyzeBtn = document.getElementById('analyze-btn');
    
    const loadingState = document.getElementById('loading-state');
    const resultSection = document.getElementById('result-section');
    
    const mainResult = document.querySelector('.main-result');
    const predictedClassEl = document.getElementById('predicted-class');
    const mainConfidenceEl = document.getElementById('main-confidence');
    const detailsList = document.getElementById('details-list');

    let currentFile = null;

    // --- XỬ LÝ SỰ KIỆN KÉO THẢ ---
    
    // Ngăn chặn hành vi mặc định của trình duyệt
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
        document.body.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    // Hiệu ứng hover khi kéo file vào
    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'), false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
    });

    // Xử lý khi thả file
    dropZone.addEventListener('drop', handleDrop, false);

    function handleDrop(e) {
        const dt = e.dataTransfer;
        const files = dt.files;
        handleFiles(files);
    }

    // Xử lý khi click vào vùng chọn để mở cửa sổ duyệt file
    dropZone.addEventListener('click', (e) => {
        if (e.target !== removeBtn && e.target.closest('#remove-btn') === null) {
            fileInput.click();
        }
    });

    // Xử lý khi chọn file bằng cửa sổ duyệt
    fileInput.addEventListener('change', function() {
        handleFiles(this.files);
    });

    // Hàm kiểm tra và xử lý file
    function handleFiles(files) {
        if (files.length === 0) return;
        
        const file = files[0];
        // Chỉ chấp nhận file ảnh
        if (!file.type.startsWith('image/')) {
            alert('Vui lòng chọn một tệp tin hình ảnh!');
            return;
        }

        currentFile = file;
        
        // Đọc và hiển thị ảnh xem trước
        const reader = new FileReader();
        reader.readAsDataURL(file);
        reader.onloadend = function() {
            imagePreview.src = reader.result;
            previewContainer.classList.remove('hidden');
            analyzeBtn.disabled = false;
            
            // Ẩn bảng kết quả cũ nếu có
            resultSection.classList.add('hidden');
        }
    }

    // Nút xóa ảnh
    removeBtn.addEventListener('click', (e) => {
        e.stopPropagation(); // Ngăn không kích hoạt sự kiện click của drop-zone
        resetState();
    });

    function resetState() {
        currentFile = null;
        fileInput.value = '';
        imagePreview.src = '';
        previewContainer.classList.add('hidden');
        analyzeBtn.disabled = true;
        resultSection.classList.add('hidden');
    }

    // --- GỌI API PHÂN TÍCH ---
    
    analyzeBtn.addEventListener('click', async () => {
        if (!currentFile) return;

        // Chuẩn bị form data
        const formData = new FormData();
        formData.append('file', currentFile);

        // Đổi trạng thái giao diện sang Loading
        analyzeBtn.disabled = true;
        analyzeBtn.innerHTML = 'Đang phân tích...';
        loadingState.classList.remove('hidden');
        resultSection.classList.add('hidden');

        try {
            // Gửi request lên server Flask
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const result = await response.json();

            if (result.error) {
                alert(`Lỗi: ${result.error}`);
            } else {
                displayResult(result);
            }
        } catch (error) {
            alert('Có lỗi xảy ra khi kết nối tới máy chủ AI.');
            console.error(error);
        } finally {
            // Khôi phục nút
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = `
                <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><line x1="11" y1="8" x2="11" y2="14"/><line x1="8" y1="11" x2="14" y2="11"/></svg>
                Phân tích lại
            `;
            loadingState.classList.add('hidden');
        }
    });

    // --- HIỂN THỊ KẾT QUẢ ---
    
    function displayResult(result) {
        // Cập nhật kết luận chính
        predictedClassEl.textContent = result.predicted_class;
        mainConfidenceEl.textContent = result.confidence.toFixed(1) + '%';
        
        // Thiết lập màu sắc: Viêm phổi (đỏ/cam), Bình thường (xanh)
        const isNormal = result.predicted_class.toLowerCase().includes('normal');
        const themeColor = isNormal ? 'var(--success-color)' : 'var(--danger-color)';
        
        mainResult.style.setProperty('--indicator-color', themeColor);
        predictedClassEl.style.color = themeColor;

        // Xóa danh sách chi tiết cũ
        detailsList.innerHTML = '';

        // Sắp xếp xác suất từ cao xuống thấp
        const sortedDetails = result.details.sort((a, b) => b.probability - a.probability);

        // Tạo các thanh trạng thái
        sortedDetails.forEach(item => {
            const isMatch = item.name === result.predicted_class;
            const barColor = isMatch ? themeColor : 'var(--text-secondary)';
            const probFormatted = item.probability.toFixed(2);

            const detailEl = document.createElement('div');
            detailEl.className = 'detail-item';
            detailEl.innerHTML = `
                <div class="detail-header">
                    <span style="color: ${isMatch ? '#fff' : 'inherit'}">${item.name}</span>
                    <span>${probFormatted}%</span>
                </div>
                <div class="progress-bg">
                    <div class="progress-bar" style="--bar-color: ${barColor};" data-width="${probFormatted}%"></div>
                </div>
            `;
            detailsList.appendChild(detailEl);
        });

        // Hiển thị section kết quả
        resultSection.classList.remove('hidden');

        // Kích hoạt animation cho các thanh tiến trình (cần delay nhẹ để trình duyệt render DOM)
        setTimeout(() => {
            const progressBars = document.querySelectorAll('.progress-bar');
            progressBars.forEach(bar => {
                bar.style.width = bar.getAttribute('data-width');
            });
        }, 50);
    }
});
