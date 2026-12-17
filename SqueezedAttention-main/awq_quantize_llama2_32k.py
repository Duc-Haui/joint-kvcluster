import json
import os
import shutil
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

# Cấu hình đường dẫn (đổi bằng biến môi trường, trùng mặc định trong README)
MODEL_PATH = os.environ.get("FP16_MODEL_PATH", os.path.expanduser("~/models/LLaMA-2-7B-32K"))
QUANT_PATH = os.environ.get("AWQ_MODEL_PATH", os.path.expanduser("~/models/LLaMA-2-7B-32K-AWQ"))

# Cấu hình lượng tử hóa (AWQ 4-bit)
quant_config = {
    "zero_point": True,         # Sử dụng zero point để độ chính xác cao hơn
    "q_group_size": 128,        # Kích thước nhóm (phổ biến nhất, tương thích tốt nhất)
    "w_bit": 4,                 # Ép xuống 4-bit
    "version": "GEMM"           # GEMM là version tối ưu tốt nhất hiện tại cho inference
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


# Bản gốc trên Hugging Face chỉ có .bin; để mặc định (True) thì transformers mới báo lỗi
has_safetensors = any(f.endswith(".safetensors") for f in os.listdir(MODEL_PATH))

print(f"1. Đang tải model gốc từ: {MODEL_PATH}")
print("Có thể mất vài phút vì model 7B FP16 nặng khoảng 14GB...")
model = AutoAWQForCausalLM.from_pretrained(
    MODEL_PATH, 
    low_cpu_mem_usage=True, 
    use_cache=False,
    safetensors=has_safetensors
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=False)

print("\n2. Đang tiến hành lượng tử hóa AWQ (Calibration & Quantization)...")
print("Quá trình này sẽ tải tập dữ liệu mẫu (mặc định là pile-val) để đo lường token quan trọng.")
print("Quá trình này có thể mất từ 30 phút - 1 tiếng tùy tốc độ GPU...")
model.quantize(tokenizer, quant_config=quant_config)

print(f"\n3. Đang lưu mô hình đã lượng tử hóa vào: {QUANT_PATH}")
os.makedirs(QUANT_PATH, exist_ok=True)
model.save_quantized(QUANT_PATH)

print("\n4. Đang lấy config và tokenizer từ model gốc...")
chep_tu_goc(MODEL_PATH, QUANT_PATH)

print(f"\n✅ HOÀN TẤT! Dùng model này: export AWQ_MODEL_PATH={QUANT_PATH}")
