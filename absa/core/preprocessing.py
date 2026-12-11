"""Versioned input transforms; fitted models must keep their own training pipeline."""

import re
import string
import unicodedata

from pyvi import ViTokenizer

from absa.core.legacy_data import remove_emote


def preprocess_neural_original(text):
    """Original Data/preprocess_for_input_infer.py, with Unicode NFC normalization."""
    text = unicodedata.normalize("NFC", text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return remove_emote(ViTokenizer.tokenize(text)).replace("\n", " ").strip()


def preprocess_svm(text):
    """Original Data/preprocess_for_ML.py training order, without fitting anything."""
    text = unicodedata.normalize("NFC", text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d", "", text)
    return remove_emote(ViTokenizer.tokenize(text)).strip()


# Original attention training transform; preserved in source order.
def basic(text):
    text = text.lower()
    text = re.sub(r"[^\w\s!?]", "", text)
    return text


def handle_slang(text):
    slang_dict = {
        "ô kêi": " ok ",
        "okie": " ok ",
        " o kê ": " ok ",
        "okey": " ok ",
        "ôkê": " ok ",
        "oki": " ok ",
        " oke ": " ok ",
        " okay": " ok ",
        "okê": " ok ",
        " okie": " ok",
        " tks ": " cám ơn ",
        "thks": " cám ơn ",
        "thanks": " cám ơn ",
        "ths": " cám ơn ",
        "thank": " cám ơn ",
        "kg ": " không ",
        "not": " không ",
        " kg ": " không ",
        '"k ': " không ",
        " kh ": " không ",
        "kô": " không ",
        "hok": " không ",
        " kp ": " không phải ",
        " kô ": " không ",
        '"ko ': " không ",
        " ko ": " không ",
        " k ": " không ",
        "khong": " không ",
        " hok ": " không ",
        "he he": " tích cực ",
        "hehe": " tích cực ",
        "hihi": " tích cực ",
        "haha": " tích cực ",
        "hjhj": " tích cực ",
        " lol ": " tiêu cực ",
        " cc ": " tiêu cực ",
        "cute": " dễ thương ",
        "huhu": " tiêu cực ",
        " vs ": " với ",
        "wa": " quá ",
        "wá": " quá",
        "j": " gì ",
        "“": " ",
        " sz ": " cỡ ",
        "size": " cỡ ",
        " đx ": " được ",
        "dk": " được ",
        "dc": " được ",
        "đk": " được ",
        "đc": " được ",
        "authentic": " chuẩn chính hãng ",
        " aut ": " chuẩn chính hãng ",
        " auth ": " chuẩn chính hãng ",
        "thick": " tích cực ",
        "store": " cửa hàng ",
        "shop": " cửa hàng ",
        "sp": " sản phẩm ",
        "gud": " tốt ",
        "god": " tốt ",
        "wel done": " tốt ",
        "good": " tốt ",
        "gút": " tốt ",
        "sấu": " xấu ",
        "gut": " tốt ",
        " tot ": " tốt ",
        " nice ": " tốt ",
        "perfect": "rất tốt",
        "bt": " bình thường ",
        "time": " thời gian ",
        "qá": " quá ",
        " ship ": " giao hàng ",
        " m ": " mình ",
        " mik ": " mình ",
        "ể": "ể",
        "product": "sản phẩm",
        "quality": "chất lượng",
        "chat": " chất ",
        "excelent": "hoàn hảo",
        "bad": "tệ",
        "fresh": " tươi ",
        "sad": " tệ ",
        "date": " hạn sử dụng ",
        "hsd": " hạn sử dụng ",
        "quickly": " nhanh ",
        "quick": " nhanh ",
        "fast": " nhanh ",
        "delivery": " giao hàng ",
        " síp ": " giao hàng ",
        "beautiful": " đẹp tuyệt vời ",
        " tl ": " trả lời ",
        " r ": " rồi ",
        " shopE ": " cửa hàng ",
        " order ": " đặt hàng ",
        "chất lg": " chất lượng ",
        " sd ": " sử dụng ",
        " dt ": " điện thoại ",
        " nt ": " nhắn tin ",
        " sài ": " xài ",
        "bjo": " bao giờ ",
        "thik": " thích ",
        " sop ": " cửa hàng ",
        " fb ": " facebook ",
        " face ": " facebook ",
        " very ": " rất ",
        "quả ng ": " quảng ",
        "dep": " đẹp ",
        " xau ": " xấu ",
        "delicious": " ngon ",
        "hàg": " hàng ",
        "qủa": " quả ",
        "iu": " yêu ",
        "fake": " giả mạo ",
        "trl": "trả lời",
        "><": " tích cực ",
        " por ": " tệ ",
        " poor ": " tệ ",
        "ib": " nhắn tin ",
        "rep": " trả lời ",
        "fback": " feedback ",
        "fedback": " feedback ",
        " h ": " giờ",
        " e ": " em",
    }

    for slang, formal in slang_dict.items():
        text = re.sub(r"\b" + slang + r"\b", formal, text)
    return text


def handle_emoji(text):
    return "".join(char for char in text if not unicodedata.category(char).startswith("So"))


def preprocess_comment(text):
    # Convert to Unicode NFC format
    text = unicodedata.normalize("NFC", text)
    text = basic(text)
    text = handle_slang(text)
    text = handle_emoji(text)
    return text


preprocess_attention = preprocess_comment
