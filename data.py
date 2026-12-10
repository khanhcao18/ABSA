import re
import string
import unicodedata

import numpy as np
from pyvi import ViTokenizer

aspect2idx = {
    "CAMERA": 0,
    "FEATURES": 1,
    "BATTERY": 2,
    "PERFORMANCE": 3,
    "DESIGN": 4,
    "GENERAL": 5,
    "PRICE": 6,
    "SCREEN": 7,
    "SER&ACC": 8,
    "STORAGE": 9,
}
sentiment2idx = {
    "Positive": 2,
    "Neutral": 1,
    "Negative": 0,
}
sample = "{FEATURES#Negative};{PERFORMANCE#Positive};{SER&ACC#Positive}"
num_aspect = 10
num_sentiment = 3


def convert_label(text):
    text = text.replace("{OTHERS};", "")
    all_aspect = text.split(";")
    all_aspect = [x.strip(r"{}") for x in all_aspect if x]
    # res=[-1 for x in range(2*num_aspect)]
    # res=np.array(res)
    res = np.zeros(2 * num_aspect)
    for x in all_aspect:
        cate, sent = x.split("#")
        if cate in aspect2idx and sent in sentiment2idx:
            cate_value = aspect2idx[cate]
            sent_value = sentiment2idx[sent]
            res[cate_value] = 1
            res[cate_value + num_aspect] = sent_value
    for idx in range(num_aspect):
        if res[idx] == 0:
            res[idx + num_aspect] = -1

    return res


punc = string.punctuation
tokenizer = ViTokenizer.tokenize

# dev_df = pd.read_csv("Dev.csv")


def lowercase(df):
    df["comment"] = df["comment"].str.lower()
    return df


def remove_punc(text):
    return text.translate(str.maketrans("", "", punc))


def final_rmv_punc(df):
    df["comment"] = df["comment"].apply(remove_punc)
    return df


def remove_num(df):
    df["comment"] = df["comment"].replace(to_replace=r"\d", value="", regex=True)
    return df


def tokenize(df):
    df["comment"] = df["comment"].apply(tokenizer)
    return df


def remove_emote(text):
    emoji_pattern = re.compile(
        "["
        "\U0001f600-\U0001f64f"  # emoticons
        "\U0001f300-\U0001f5ff"  # symbols & pictographs
        "\U0001f680-\U0001f6ff"  # transport & map symbols
        "\U0001f1e0-\U0001f1ff"  # flags
        "\U0001f1f2-\U0001f1f4"  # Macau flag
        "\U0001f1e6-\U0001f1ff"  # flags
        "\U00002702-\U000027b0"  # other symbols
        "\U000024c2-\U0001f251"  # enclosed characters
        "\U0001f926-\U0001f937"  # gestures
        "\U0001f1f2"  # specific characters
        "\U0001f1f4"
        "\U0001f620"
        "\u200d"
        "\u2640-\u2642"  # gender symbols
        "]+",
        flags=re.UNICODE,
    )

    # Substitute emojis with a space
    text = emoji_pattern.sub(r" ", text)
    return text


def final_remove_emote(df):
    df["comment"] = df["comment"].apply(remove_emote)
    return df


def remove_newline(text):
    # Replace newline characters with a single space
    return text.replace("\n", " ")


def final_remove_newline(df):
    df["comment"] = df["comment"].apply(remove_newline)
    return df


def normalize_acronyms(sent):
    text = sent
    replace_list = {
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
        "⭐": "star ",
        "*": "star ",
        "🌟": "star ",
        "🎉": " tích cực ",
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
        " r ": " rồi ",
        " shopE ": " cửa hàng ",
        " order ": " đặt hàng ",
        "chất lg": " chất lượng ",
        " sd ": " sử dụng ",
        " dt ": " điện thoại ",
        " nt ": " nhắn tin ",
        " tl ": " trả lời ",
        " sài ": " xài ",
        "bjo": " bao giờ ",
        "thik": " thích ",
        " sop ": " cửa hàng ",
        " fb ": " facebook ",
        " face ": " facebook ",
        " very ": " rất ",
        "quả ng ": " quảng  ",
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
    for k, v in replace_list.items():
        text = text.replace(k, v)
    return text


def final_normalize_acronyms(df):
    df["comment"] = df["comment"].apply(normalize_acronyms)
    return df


def preprocess(df):
    df.drop(["n_star", "date_time"], axis=1, inplace=True)
    df = final_remove_emote(df)
    df = final_remove_newline(df)
    df = remove_num(df)
    df = lowercase(df)
    df = final_normalize_acronyms(df)
    df = final_rmv_punc(df)
    df = tokenize(df)

    df["label"] = df["label"].apply(convert_label)
    return df


def preprocess_text(comment):
    """Normalize Vietnamese text without requiring training CSV files.

    Keep digits and avoid acronym substitution to preserve checkpoint inputs.
    """
    comment = unicodedata.normalize("NFC", comment).lower()
    comment = remove_emote(remove_newline(comment))
    comment = comment.translate(str.maketrans({char: " " for char in punc}))
    comment = " ".join(comment.split())
    return " ".join(tokenizer(comment).split()) if comment else ""
