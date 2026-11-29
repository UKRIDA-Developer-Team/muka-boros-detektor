import html
import threading

import streamlit as st
from PIL import Image, ImageOps

from feed_assets import POSTS, STORY_ACCOUNTS, Post, blurred_data_uri, format_count, render_scene
from iterations import ITERATIONS
from model import crop_face, load_face_detector, load_model, predict_age

AGE_LIMIT = 18
FEED_WIDTH = 470
FONT_STACK = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'

st.set_page_config(page_title="Restricted feed", page_icon=":material/18_up_rating:")


@st.cache_resource
def get_model(path_str: str, dropout: float):
    return load_model(path_str, dropout=dropout)


@st.cache_resource
def get_face_detector():
    return load_face_detector(), threading.Lock()


@st.cache_resource
def get_scene(scene: str) -> Image.Image:
    return render_scene(scene)


@st.cache_data
def get_blurred_scene(scene: str) -> str:
    return blurred_data_uri(render_scene(scene))


st.session_state.setdefault("age_check", None)

available_iterations = [it for it in ITERATIONS if it.resolve_checkpoint() is not None]

if not available_iterations:
    st.error("No model checkpoint found in `age-gating/models/`.", icon=":material/error:")
    st.stop()

iteration = available_iterations[-1]
threshold = iteration.recommended_t

with st.sidebar:
    age_check = st.session_state.age_check
    if age_check is not None:
        st.metric("Last estimate", f"{round(age_check['age'])} years", border=True)
        if st.button("Reset verification", icon=":material/restart_alt:", width="stretch"):
            st.session_state.age_check = None
            st.rerun()

model = get_model(str(iteration.resolve_checkpoint()), iteration.dropout)


def avatar_html(username: str, color: str, size: int, ring: bool) -> str:
    initial = html.escape(username[0].upper())
    ring_style = (
        "padding:2px;background:linear-gradient(45deg,#feda75,#fa7e1e,#d62976,#962fbf,#4f5bd5);"
        if ring else ""
    )
    return (
        f'<div style="border-radius:50%;{ring_style}flex-shrink:0">'
        f'<div style="width:{size}px;height:{size}px;border-radius:50%;background:{color};'
        f"border:2px solid rgb(var(--feed-bg));display:flex;align-items:center;justify-content:center;"
        f'color:white;font-weight:600;font-size:{size * 0.42:.0f}px">{initial}</div></div>'
    )


def render_styles() -> None:
    blurred_rules = "".join(
        f".st-key-locked-{post.post_id}{{background-image:linear-gradient(rgba(0,0,0,.35),rgba(0,0,0,.35)),"
        f"url({get_blurred_scene(post.scene)});}}"
        for post in POSTS if post.restricted
    )
    is_dark = st.context.theme.type == "dark"
    feed_bg, feed_secondary = ("14, 17, 23", "168, 168, 168") if is_dark else ("255, 255, 255", "115, 115, 115")
    st.html(
        f"""
        <style>
        .st-key-feed {{ --feed-bg: {feed_bg}; --feed-secondary: {feed_secondary}; font-family: {FONT_STACK}; }}
        .st-key-feed p {{ font-size: 14px; margin-bottom: 0; }}
        .st-key-feed .feed-muted {{ color: rgb(var(--feed-secondary)); }}
        .st-key-feed img {{ border-radius: 4px; }}
        [class*="st-key-locked-"] {{
            aspect-ratio: 1 / 1; border-radius: 4px; background-size: cover; background-position: center;
            padding: 32px; text-align: center;
        }}
        [class*="st-key-locked-"] p, [class*="st-key-locked-"] span, [class*="st-key-locked-"] h2 {{
            color: white !important; text-align: center;
        }}
        [class*="st-key-locked-"] h2 {{ padding: 0; }}
        [class*="st-key-actions-"] p {{ font-size: 24px; }}
        [class*="st-key-locked-"] button {{
            background: transparent; color: white; border: 1px solid rgba(255,255,255,.8); border-radius: 8px;
        }}
        [class*="st-key-locked-"] button:hover {{ background: rgba(255,255,255,.15); color: white; border-color: white; }}
        {blurred_rules}
        </style>
        """
    )


def render_stories() -> None:
    items = "".join(
        f'<div style="display:flex;flex-direction:column;align-items:center;gap:4px;width:66px">'
        f"{avatar_html(name, color, 56, ring=True)}"
        f'<span style="font-size:12px;max-width:66px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">'
        f"{html.escape(name)}</span></div>"
        for name, color in STORY_ACCOUNTS
    )
    st.html(f'<div style="display:flex;gap:12px;overflow-x:auto;padding:8px 0 16px">{items}</div>')


def render_post_header(post: Post) -> None:
    location = (
        f'<div class="feed-muted" style="font-size:12px">{html.escape(post.location)}</div>' if post.location else ""
    )
    st.html(
        f'<div style="display:flex;align-items:center;gap:10px">'
        f"{avatar_html(post.username, post.avatar_color, 32, ring=False)}"
        f'<div style="flex:1;line-height:1.25"><div style="font-size:14px"><b>{html.escape(post.username)}</b>'
        f'<span class="feed-muted"> &bull; {post.posted_ago}</span></div>{location}</div>'
        f'<div style="font-size:20px;letter-spacing:1px">&middot;&middot;&middot;</div></div>'
    )


def is_unlocked() -> bool:
    age_check = st.session_state.age_check
    return age_check is not None and age_check["status"] == "verified"


def render_locked_media(post: Post) -> None:
    age_check = st.session_state.age_check
    needs_extra_check = age_check is not None and age_check["status"] == "needs_extra_check"
    with st.container(key=f"locked-{post.post_id}", vertical_alignment="center", horizontal_alignment="center"):
        if needs_extra_check:
            st.markdown("## :material/badge:")
            st.markdown("**We couldn't confirm your age**")
            st.markdown(
                f"Your estimated age is below {age_check['threshold']}. "
                f"To see this post, confirm your age with an ID."
            )
            if st.button("Try again", key=f"unlock-{post.post_id}", icon=":material/photo_camera:"):
                verify_age_dialog(post)
        else:
            st.markdown("## :material/visibility_off:")
            st.markdown("**Age-restricted content**")
            st.markdown(f"{post.restriction_reason} Confirm you're {AGE_LIMIT} or older to see it.")
            if st.button("Verify age to see post", key=f"unlock-{post.post_id}"):
                verify_age_dialog(post)


def render_post(post: Post) -> None:
    with st.container(key=f"post-{post.post_id}", gap="small"):
        render_post_header(post)
        if post.restricted and not is_unlocked():
            render_locked_media(post)
        else:
            st.image(get_scene(post.scene), width="stretch", alt=f"Post by {post.username}")
        with st.container(key=f"actions-{post.post_id}", horizontal=True, horizontal_alignment="distribute"):
            st.markdown(":material/favorite: &nbsp; :material/chat_bubble: &nbsp; :material/send:")
            st.markdown(":material/bookmark:")
        st.markdown(f"**{format_count(post.likes)} likes**")
        st.markdown(f"**{post.username}** {post.caption}")
        st.html(f'<span class="feed-muted" style="font-size:14px">View all {post.comments} comments</span>')
        st.divider()


@st.dialog("Confirm your age", icon=":material/18_up_rating:")
def verify_age_dialog(post: Post) -> None:
    st.markdown(
        f"**{post.username}** limits this post to people aged {AGE_LIMIT} and older. "
        "We'll estimate your age from a photo of your face."
    )
    source = st.segmented_control(
        "Photo source",
        [":material/photo_camera: Camera", ":material/upload: Upload"],
        default=":material/photo_camera: Camera",
        required=True,
        label_visibility="collapsed",
    )
    if source == ":material/photo_camera: Camera":
        picture = st.camera_input("Take a selfie", label_visibility="collapsed")
    else:
        picture = st.file_uploader("Upload a photo of your face", type=["jpg", "jpeg", "png"])
    st.caption("Your photo is only used for this estimate and isn't saved.")

    if picture is None:
        return

    face_detector, detector_lock = get_face_detector()
    with st.spinner("Estimating your age..."):
        image = ImageOps.exif_transpose(Image.open(picture))
        with detector_lock:
            face = crop_face(face_detector, image)
        age = None if face is None else predict_age(model, face, tta_flip=iteration.tta_flip)

    if age is None:
        st.warning(
            "No face detected. Make sure your face is clearly visible, facing the camera, and well lit.",
            icon=":material/face_retouching_off:",
        )
        return

    passed = age >= threshold
    st.session_state.age_check = {
        "status": "verified" if passed else "needs_extra_check",
        "age": age,
        "threshold": threshold,
    }
    if passed:
        st.session_state.toast = f"Age confirmed (estimated {round(age)} years). Restricted posts are now visible."
    st.rerun()


if "toast" in st.session_state:
    st.toast(st.session_state.pop("toast"), icon=":material/verified_user:")

render_styles()

with st.container(horizontal=True, horizontal_alignment="center"):
    with st.container(key="feed", width=FEED_WIDTH, gap="medium"):
        st.markdown("### Restricted content demo")
        st.caption(
            "A simulated social feed. Posts that promote age-restricted products stay hidden until "
            "the face age estimate passes the threshold. All accounts and photos are fictional."
        )
        render_stories()
        for post in POSTS:
            render_post(post)
