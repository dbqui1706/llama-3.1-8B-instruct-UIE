# Trích Xuất Thông Tin Thống Nhất với Mô Hình Ngôn Ngữ Lớn

## 📋 Tổng Quan

Repository này chứa triển khai của đề tài **"Nghiên cứu ứng dụng của LLM (Large Language Model) để giải quyết bài toán đa tác vụ cho nhiệm vụ IE (Information Extraction)"** - một dự án nghiên cứu phát triển framework Trích xuất Thông tin Thống nhất (UIE) hiệu quả dựa trên LLaMA-3.1-8B-Instruct.
![Architecture](https://private-user-images.githubusercontent.com/95676025/477645808-fd1aaf2d-83e2-40c7-9842-568e0404ebe4.png?jwt=eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJnaXRodWIuY29tIiwiYXVkIjoicmF3LmdpdGh1YnVzZXJjb250ZW50LmNvbSIsImtleSI6ImtleTUiLCJleHAiOjE3NTUxMDMxMTQsIm5iZiI6MTc1NTEwMjgxNCwicGF0aCI6Ii85NTY3NjAyNS80Nzc2NDU4MDgtZmQxYWFmMmQtODNlMi00MGM3LTk4NDItNTY4ZTA0MDRlYmU0LnBuZz9YLUFtei1BbGdvcml0aG09QVdTNC1ITUFDLVNIQTI1NiZYLUFtei1DcmVkZW50aWFsPUFLSUFWQ09EWUxTQTUzUFFLNFpBJTJGMjAyNTA4MTMlMkZ1cy1lYXN0LTElMkZzMyUyRmF3czRfcmVxdWVzdCZYLUFtei1EYXRlPTIwMjUwODEzVDE2MzMzNFomWC1BbXotRXhwaXJlcz0zMDAmWC1BbXotU2lnbmF0dXJlPTNlZTI3OTIwZDA0NmM5MzMwYzVhOGY0YmVmNTE0ZmE4MTg5NDUyMGI4ZWZiMTFiN2EyNDU0MjhlODU1YTBjYmUmWC1BbXotU2lnbmVkSGVhZGVycz1ob3N0In0.gkVGhEAvK2seejAPv0yC_zMGVMvK2YmHgtzGmCPd2vs)
### Tính Năng Chính

- **Học Đa Tác Vụ**: Xử lý ba tác vụ IE cốt lõi:
  - **NER** (Nhận diện Thực thể Có tên)
  - **RE** (Trích xuất Quan hệ) 
  - **EE** (Trích xuất Sự kiện)

- **Tinh Chỉnh Tham Số Hiệu Quả**: Kết hợp Rank-Stabilized LoRA (rsLoRA) với QLoRA quantization
- **Chiến Lược Cân Bằng Dữ Liệu**: Cân bằng hai cấp độ với thuật toán round-robin scheduling và oversampling
- **Instruction Tuning**: Sử dụng hướng dẫn ngôn ngữ tự nhiên để chỉ định tác vụ

## 🎯 Hiệu Suất

Phương pháp của chúng tôi đạt kết quả tiên tiến nhất trên benchmark IE INSTRUCTIONS (31 bộ dữ liệu):

| Tác Vụ | F1-Score | Cải Thiện so với InstructUIE |
|---------|----------|-------------------------------|
| NER | 86.28% | +1.06% |
| RE | 81.06% | +13.08% |
| EE (Trigger) | 87.47% | +15.78% |
| EE (Argument) | 89.60% | +23.14% |

## 🛠️ Cài Đặt

### Yêu Cầu Hệ Thống

- Python 3.10+
- CUDA 11.8+ (để hỗ trợ GPU)
- Bộ nhớ GPU >8GB (Nhanh nhất là >40GB)
### Thiết Lập Môi Trường

```bash
# Clone repository
git clone https://github.com/dbqui1706/llama-3.1-8B-instruct-UIE.git
cd llama-3.1-8B-instruct-UIE

# Cài đặt dependencies
pip install -r requirements.txt

# Cài đặt các gói bổ sung
pip install unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git
pip install xformers trl peft accelerate bitsandbytes
```

### Các Gói Phụ Thuộc Cần Thiết

```text
torch>=2.0.0
transformers>=4.36.0
unsloth>=2024.1
trl>=0.7.0
peft>=0.7.0
accelerate>=0.25.0
bitsandbytes>=0.42.0
datasets>=2.16.0
wandb>=0.16.0
pandas>=1.5.0
tqdm>=4.65.0
```

## 📁 Cấu Trúc Dự Án

```
├── components/
│   └── arguments/          # Tham số huấn luyện và cấu hình
├── train/
│   └── train.py           # Script huấn luyện chính
├── evaluate/
│   ├── ner_predict.py     # Đánh giá NER
│   ├── re_predict.py      # Đánh giá RE
│   └── ee_predict.py      # Đánh giá EE
├── metrics/
│   ├── evaluator.py       # Trình đánh giá chính
│   ├── metrics.py         # Tính toán metrics
│   └── parsers.py         # Phân tích đầu ra
├── utils/
│   ├── balance_class.py   # Tiện ích cân bằng dữ liệu
│   ├── system_prompt.py   # Prompts theo tác vụ cụ thể
│   └── util.py           # Tiện ích chung
├── scripts/
│   └── train.sh          # Script huấn luyện
└── data/
    ├── train/            # Dữ liệu huấn luyện
    └── benchmark/        # Dữ liệu kiểm tra
```

## 🚀 Hướng Dẫn Nhanh

### 1. Chuẩn Bị Dữ Liệu

Dữ liệu tôi sử dụng: [InstructUIE](https://github.com/BeyonderXX/InstructUIE)

Chuẩn bị bộ dữ liệu theo định dạng yêu cầu:

```python
# Cân bằng dữ liệu
python utils/balance_class.py

# Script sẽ tạo ra các bộ dữ liệu đã cân bằng:
# - data/train/data.json (dữ liệu đa tác vụ kết hợp)
# - data/train/ner_data.json 
# - data/train/re_data.json
# - data/train/ee_data.json
```

### 2. Huấn Luyện

```bash
# Sử dụng script có sẵn
bash scripts/train.sh
```

### 3. Đánh Giá

```bash
# Đánh giá tác vụ NER
python evaluate/ner_predict.py

# Đánh giá tác vụ RE  
python evaluate/re_predict.py

# Đánh giá tác vụ EE
python evaluate/ee_predict.py
```

### 4. Tính Toán Metrics

```python
from metrics.evaluator import TaskEvaluator

evaluator = TaskEvaluator()

# Cho NER
metrics = evaluator.calculate_metrics(predictions, labels, 'NER')

# Cho RE  
metrics = evaluator.calculate_metrics(predictions, labels, 'RE')

# Cho EE (kết hợp)
metrics = evaluator.calculate_ee_combined_metrics(predictions, labels)

print(f"F1-Score: {metrics['f1']:.4f}")
```

### Chiến Lược Cân Bằng Dữ Liệu

Phương pháp cân bằng hai cấp độ của chúng tôi:

1. **Cân Bằng Nội Tác Vụ**: Cân bằng các bộ dữ liệu trong mỗi tác vụ (NER/RE/EE)
2. **Cân Bằng Liên Tác Vụ**: Cân bằng giữa các tác vụ khác nhau
3. **Round-robin Scheduling**: Đảm bảo tiếp xúc đồng đều với tất cả bộ dữ liệu

### Mẫu Instruction

```python
# Mẫu NER
ner_prompt = """
    Extract entities from the text **strictly using ONLY the provided Entity List** below and **MUST** strictly adhere to the output format.
    Format output as '<entity tag>: <entity name>' and separated multiple entities by '|'. Return 'None' if no entities are identified.
    Entity List: {labels}
    Text: {text}
"""

# Mẫu RE  
re_prompt = """
    Extract relationships between entities in text **strictly using ONLY the provided Relationship List** below and **MUST** strictly adhere to the output format.
    Format each relationship as '<relation_type>: <head_entity>, <tail_entity>' and separated multiple relationship by '|'. Return 'None' if no relationships are identified.
    Relationship List: {labels}
    Text: {text}
"""

# Mẫu EE
ee_prompt = """
    Extract events and their components from text **strictly using ONLY the provided Event List** below and **MUST** strictly adhere to the output format.
    Format output as '<event_type>: <trigger_word> | <role1>: <argument1> | <role2>: <argument2>' and separate multiple events with '|'. Return 'None' if no events are identified.
    Event List: {labels}
    Text: {text}
"""
```

## 📈 Phân Tích Kết Quả

### Kết Quả Học Có Giám Sát

| Loại Bộ Dữ Liệu | Phương Pháp Của Chúng Tôi | InstructUIE | Cải Thiện |
|------------------|----------------------------|-------------|-----------|
| **NER (20 bộ dữ liệu)** | **86.28%** | 85.22% | +1.06% |
| **RE (8 bộ dữ liệu)** | **81.06%** | 67.98% | +13.08% |
| **EE (3 bộ dữ liệu)** | **87.47%/89.60%** | 71.69%/66.46% | +15.78%/+23.14% |

### Hiệu Suất Zero-shot

| Tác Vụ | Phương Pháp Của Chúng Tôi | InstructUIE | Khoảng Cách |
|---------|----------------------------|-------------|-------------|
| NER | 44.78% | 49.36% | -4.58% |
| RE | 20.18% | 37.38% | -17.20% |

## 🔧 Tệp Cấu Hình

### Tham Số Huấn Luyện

Các tham số huấn luyện chính trong `components/arguments/`:

- **ModelArguments**: Lựa chọn mô hình và cài đặt quantization
- **LoraArguments**: Cấu hình LoRA và target modules  
- **DataArguments**: Đường dẫn bộ dữ liệu và tùy chọn tiền xử lý

### Yêu Cầu Hệ Thống

- **Bộ nhớ**: 8GB+ bộ nhớ GPU để huấn luyện (Mất khoảng 2 ngày nếu A100 thì < 1 ngày)
- **Lưu trữ**: 10GB+ cho bộ dữ liệu và checkpoints
- **Tính toán**: GPU tương thích CUDA

## 📚 Citation

Nếu bạn sử dụng công trình này trong nghiên cứu của mình, vui lòng trích dẫn:

```bibtex
@thesis{qui2025uie,
  title={Nghiên cứu ứng dụng của LLM (Large Language Model) để giải quyết bài toán đa tác vụ cho nhiệm vụ IE (Information Extraction)},
  author={Đặng Bá Quí},
  year={2025},
  school={Trường Đại học Nông Lâm TP HCM},
}
```

## 📧 Liên Hệ

- **Tác giả**: Đặng Bá Quí
- **Email**: [21130500@st.hcmuaf.edu.com]
- **Trường**: Trường Đại học Nông Lâm TP HCM

## 📄 Lincese

Dự án này được cấp phép theo Giấy phép MIT - xem tệp [LICENSE](LICENSE) để biết chi tiết.

## 🙏 Lời Cảm Ơn

- **Giảng viên hướng dẫn**: TS. Nguyễn Văn Dũ
- **Đơn vị**: Khoa Công nghệ thông tin, Trường Đại học Nông Lâm TP HCM
- **Frameworks**: Unsloth, Transformers, PEFT
- **Mô hình gốc**: LLaMA-3.1-8B-Instruct

---

⭐ **Hãy star repository này nếu bạn thấy hữu ích!**
