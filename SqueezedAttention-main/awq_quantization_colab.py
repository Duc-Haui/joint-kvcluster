import os
import json
import random
import shutil
import inspect
import numpy as np
import torch
import transformers
import transformers.activations

# ─── SEED ────────────────────────────────────────────────────────────────────
# AutoAWQ đã tự cố định thứ tự mẫu hiệu chuẩn (dataset.shuffle(seed=42)); seed ở
# đây chỉ để chắc chắn. Trọng số còn phụ thuộc phiên bản AutoAWQ và độ dài hiệu
# chuẩn, nên phải ghi lại hai thứ đó (dòng in phiên bản bên dưới).
SEED = 42
os.environ.setdefault("PYTHONHASHSEED", str(SEED))
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Bỏ qua lỗi thiếu PytorchGELUTanh ở các bản transformers mới
if not hasattr(transformers.activations, 'PytorchGELUTanh'):
    class PytorchGELUTanh(torch.nn.Module):
        def forward(self, input):
            return torch.nn.functional.gelu(input, approximate="tanh")
    transformers.activations.PytorchGELUTanh = PytorchGELUTanh

import awq
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

MODEL_PATH = os.environ.get("FP16_MODEL_PATH", "/content/LLaMA-2-7B-32K")
QUANT_PATH = os.environ.get("AWQ_MODEL_PATH", "/content/LLaMA-2-7B-32K-AWQ")

# ─── Độ dài chuỗi hiệu chuẩn ─────────────────────────────────────────────────
# Mặc định của AutoAWQ là 512 token, trong khi ngữ cảnh qasper có trung vị
# ~3.400 token và 100% mẫu dài hơn 512. AWQ chọn scale theo biên độ activation
# quan sát lúc hiệu chuẩn, nên hiệu chuẩn quá ngắn so với lúc chạy là điểm yếu
# dễ bị hỏi khi bảo vệ. 2048 là thoả hiệp giữa độ khớp và thời gian chạy.
# Đặt lại = 512 nếu muốn bám sát cấu hình mặc định của thư viện.
MAX_CALIB_SEQ_LEN = 2048
MAX_CALIB_SAMPLES = 128

quant_config = {
    "zero_point": True,
    "q_group_size": 128,   # chia hết 4096 và 11008 → không có nhóm lẻ
    "w_bit": 4,
    "version": "GEMM"
}


# ─── HOÀN THIỆN THƯ MỤC AWQ TỪ MODEL GỐC ─────────────────────────────────────
# Repo này nạp model bằng transformers 4.40. Bản transformers mới (Colab) ghi
# config và tokenizer theo định dạng mà 4.40 không đọc được:
#   4.57: rope_scaling có thêm khoá rope_type → LlamaConfig báo ValueError
#   5.x : rope_scaling đổi thành rope_parameters (4.40 bỏ qua, mất rope âm thầm),
#         không ghi tokenizer.model
# Nên lấy các khoá này và file tokenizer từ model gốc. Không cần chép trọng số
# (save_quantized đã ghi đủ), và đừng chép đè cả config.json gốc: sẽ mất
# quantization_config, model không còn được nạp như AWQ.
def chep_tu_goc(src, dst):
    with open(os.path.join(src, "config.json"), encoding="utf-8") as f:
        goc = json.load(f)
    with open(os.path.join(dst, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    for k in ("rope_scaling", "rope_theta", "max_position_embeddings", "torch_dtype"):
        if k in goc:
            cfg[k] = goc[k]
    cfg.pop("rope_parameters", None)
    with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    for ten in ("tokenizer.model", "tokenizer.json", "tokenizer_config.json",
                "special_tokens_map.json", "added_tokens.json"):
        if os.path.exists(os.path.join(src, ten)):
            shutil.copy2(os.path.join(src, ten), os.path.join(dst, ten))
            print("   đã chép", ten)

    # Kiểm tra: dừng ngay nếu thư mục chưa dùng được
    loi = []
    if cfg.get("rope_scaling") != goc.get("rope_scaling"):
        loi.append("rope_scaling khác model gốc")
    if "quantization_config" not in cfg:
        loi.append("config.json thiếu quantization_config")
    if not os.path.exists(os.path.join(dst, "tokenizer.model")):
        loi.append("thiếu tokenizer.model")
    if not any(f.endswith(".safetensors") for f in os.listdir(dst)):
        loi.append("không có file trọng số .safetensors")
    if loi:
        raise SystemExit("❌ Thư mục AWQ chưa dùng được: " + "; ".join(loi))
    print("   rope_scaling:", cfg.get("rope_scaling"))


# Ghi lại phiên bản để đưa vào phần môi trường của báo cáo
print("torch:", torch.__version__,
      "| transformers:", transformers.__version__,
      "| autoawq:", getattr(awq, "__version__", "n/a"),
      "| seed:", SEED)

# safetensors: tự dò thay vì ép cứng False — thư mục model có thể chỉ có
# .safetensors, khi đó ép False sẽ gãy lúc nạp.
has_safetensors = any(f.endswith(".safetensors") for f in os.listdir(MODEL_PATH))
print(f"1. Đang tải model gốc từ: {MODEL_PATH} (safetensors={has_safetensors})")
model = AutoAWQForCausalLM.from_pretrained(
    MODEL_PATH,
    low_cpu_mem_usage=True,
    use_cache=False,
    safetensors=has_safetensors,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=False)

# Tên tham số hiệu chuẩn đổi giữa các phiên bản AutoAWQ, nên chỉ truyền những
# tham số mà bản đang cài thực sự khai báo — tránh TypeError giữa chừng.
wanted = {
    "max_calib_seq_len": MAX_CALIB_SEQ_LEN,
    "max_calib_samples": MAX_CALIB_SAMPLES,
}
supported = set(inspect.signature(model.quantize).parameters)
calib_kwargs = {k: v for k, v in wanted.items() if k in supported}
skipped = [k for k in wanted if k not in supported]
if skipped:
    print(f"   [chú ý] bản AutoAWQ này không có tham số {skipped} → dùng mặc định thư viện")

print(f"\n2. Đang tiến hành lượng tử hóa AWQ... (calib: {calib_kwargs or 'mặc định'})")
model.quantize(tokenizer, quant_config=quant_config, **calib_kwargs)

print(f"\n3. Đang lưu mô hình đã lượng tử hóa vào: {QUANT_PATH}")
os.makedirs(QUANT_PATH, exist_ok=True)
model.save_quantized(QUANT_PATH)

print("\n4. Đang lấy config và tokenizer từ model gốc...")
chep_tu_goc(MODEL_PATH, QUANT_PATH)

print("\n✅ HOÀN TẤT AWQ!")
