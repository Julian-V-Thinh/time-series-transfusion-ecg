"""Hằng số dùng chung (theo bài báo Niroshana et al., Sci. Rep. 13:11039, 2023)."""

FS = 360          # tần số lấy mẫu chuẩn (Hz)
M = 512           # độ dài đầu vào cố định của CNN (~1.4 s)
N_ALT = 24        # 12 mẫu dương + 12 mẫu âm cho mỗi nhịp
N_POS = 12

# 48 record của MIT-BIH Arrhythmia Database
MITBIH_RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119",
    "121", "122", "123", "124",
    "200", "201", "202", "203", "205", "207", "208", "209", "210",
    "212", "213", "214", "215", "217", "219", "220", "221", "222", "223",
    "228", "230", "231", "232", "233", "234",
]

# Các ký hiệu annotation được coi là nhịp tim (bỏ qua nhãn không phải nhịp)
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ")
