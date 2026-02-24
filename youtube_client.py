import requests
from urllib.parse import urlparse, parse_qs

YOUTUBE_COMMENT_THREADS = "https://www.googleapis.com/youtube/v3/commentThreads"

def extract_video_id(url_or_id: str) -> str | None:
    """
    Mendukung:
    - ID langsung
    - https://www.youtube.com/watch?v=<id>
    - https://youtu.be/<id>
    - https://www.youtube.com/shorts/<id>
    - https://www.youtube.com/embed/<id>
    """
    if not url_or_id:
        return None

    s = url_or_id.strip()

    # Jika tampak seperti ID langsung
    if "http" not in s and "/" not in s and "?" not in s and len(s) >= 8:
        return s

    try:
        u = urlparse(s)
        host = (u.netloc or "").lower()
        path = (u.path or "").strip("/")

        if "youtube.com" in host:
            qs = parse_qs(u.query)
            if "v" in qs and qs["v"]:
                return qs["v"][0]

            if path.startswith("shorts/"):
                return path.split("/", 2)[1]

            if path.startswith("embed/"):
                return path.split("/", 2)[1]

        if "youtu.be" in host:
            if path:
                return path.split("/", 1)[0]

        return None
    except Exception:
        return None

def fetch_comments(video_id: str, api_key: str, max_comments: int = 500) -> list[dict]:
    """
    Mengambil top-level comments (bukan reply) sampai max_comments.
    """
    if not video_id:
        raise ValueError("video_id kosong.")
    if not api_key:
        raise ValueError("api_key kosong.")

    comments: list[dict] = []
    page_token = None

    while len(comments) < max_comments:
        params = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": 100,
            "textFormat": "plainText",
            "key": api_key,
        }
        if page_token:
            params["pageToken"] = page_token

        r = requests.get(YOUTUBE_COMMENT_THREADS, params=params, timeout=30)
        if r.status_code != 200:
            try:
                payload = r.json()
            except Exception:
                payload = {"error": {"message": r.text}}
            msg = payload.get("error", {}).get("message", "Gagal mengambil komentar.")
            raise RuntimeError(f"YouTube API error ({r.status_code}): {msg}")

        data = r.json()
        items = data.get("items", [])

        for it in items:
            sn = (
                it.get("snippet", {})
                  .get("topLevelComment", {})
                  .get("snippet", {})
            )
            text = sn.get("textDisplay") or sn.get("textOriginal") or ""
            comments.append({
                "comment_id": it.get("id", ""),
                "author": sn.get("authorDisplayName", ""),
                "published_at": sn.get("publishedAt", ""),
                "like_count": sn.get("likeCount", 0),
                "comment_text": text,
            })
            if len(comments) >= max_comments:
                break

        page_token = data.get("nextPageToken")
        if not page_token:
            break

    return comments
