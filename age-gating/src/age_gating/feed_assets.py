import base64
import io
import math
import random
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFilter

IMAGE_SIZE = 600
BLUR_RADIUS = 28


@dataclass(frozen=True)
class Post:
    post_id: str
    username: str
    display_name: str
    avatar_color: str
    posted_ago: str
    location: str | None
    scene: str
    likes: int
    comments: int
    caption: str
    restricted: bool = False
    restriction_reason: str = ""


POSTS: tuple[Post, ...] = (
    Post(
        post_id="sunset",
        username="senja.di.pantai",
        display_name="Senja di Pantai",
        avatar_color="#f58529",
        posted_ago="2h",
        location="Pantai Kuta",
        scene="sunset",
        likes=1284,
        comments=37,
        caption="Golden hour never misses. Who else is chasing sunsets this weekend?",
    ),
    Post(
        post_id="cocktail",
        username="bar.nusantara",
        display_name="Bar Nusantara",
        avatar_color="#8a3ab9",
        posted_ago="5h",
        location="Jakarta Selatan",
        scene="cocktail",
        likes=842,
        comments=21,
        caption="New signature cocktail menu drops tonight. Happy hour starts at 7 PM.",
        restricted=True,
        restriction_reason="This post promotes alcoholic drinks and is limited to adults.",
    ),
    Post(
        post_id="city",
        username="kota.malam",
        display_name="Kota Malam",
        avatar_color="#4c68d7",
        posted_ago="8h",
        location=None,
        scene="city",
        likes=3109,
        comments=88,
        caption="The city looks different after midnight.",
    ),
    Post(
        post_id="cigar",
        username="lounge.tembakau",
        display_name="Lounge Tembakau",
        avatar_color="#bc2a8d",
        posted_ago="1d",
        location="Bandung",
        scene="cigar",
        likes=415,
        comments=9,
        caption="Premium cigar tasting night, limited seats available.",
        restricted=True,
        restriction_reason="This post promotes tobacco products and is limited to adults.",
    ),
    Post(
        post_id="ocean",
        username="jalan.jalan.id",
        display_name="Jalan Jalan",
        avatar_color="#2bb3a3",
        posted_ago="2d",
        location="Raja Ampat",
        scene="ocean",
        likes=5520,
        comments=142,
        caption="Water this clear should be illegal.",
    ),
)

STORY_ACCOUNTS: tuple[tuple[str, str], ...] = (
    ("senja.di.pantai", "#f58529"),
    ("kota.malam", "#4c68d7"),
    ("jalan.jalan.id", "#2bb3a3"),
    ("kopi.pagi", "#e1306c"),
    ("kampus.hari.ini", "#fd1d1d"),
    ("foto.jalanan", "#833ab4"),
)


def vertical_gradient(size: int, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> Image.Image:
    gradient = Image.new("RGB", (1, size))
    for y in range(size):
        ratio = y / (size - 1)
        gradient.putpixel((0, y), tuple(round(a + (b - a) * ratio) for a, b in zip(top, bottom)))
    return gradient.resize((size, size))


def draw_sunset(size: int) -> Image.Image:
    image = vertical_gradient(size, (255, 154, 68), (120, 40, 120))
    draw = ImageDraw.Draw(image)
    draw.ellipse((size * 0.32, size * 0.38, size * 0.68, size * 0.74), fill=(255, 214, 120))
    draw.rectangle((0, size * 0.62, size, size), fill=(40, 30, 80))
    for row in range(6):
        y = size * (0.66 + row * 0.05)
        draw.line((size * 0.38 - row * 12, y, size * 0.62 + row * 12, y), fill=(255, 190, 110), width=3)
    return image


def draw_ocean(size: int) -> Image.Image:
    image = vertical_gradient(size, (120, 210, 240), (10, 90, 150))
    draw = ImageDraw.Draw(image)
    for row in range(9):
        y_base = size * (0.35 + row * 0.08)
        points = [(x, y_base + 10 * math.sin(x / 40 + row)) for x in range(0, size + 20, 20)]
        draw.line(points, fill=(220, 245, 255), width=3)
    draw.polygon([(size * 0.1, size * 0.36), (size * 0.25, size * 0.2), (size * 0.42, size * 0.36)], fill=(40, 120, 80))
    return image


def draw_city(size: int) -> Image.Image:
    image = vertical_gradient(size, (20, 24, 60), (60, 30, 90))
    draw = ImageDraw.Draw(image)
    rng = random.Random(7)
    x = 0
    while x < size:
        width = rng.randint(50, 110)
        height = rng.randint(int(size * 0.25), int(size * 0.7))
        top = size - height
        draw.rectangle((x, top, x + width, size), fill=(15, 15, 35))
        for wy in range(top + 12, size - 10, 22):
            for wx in range(x + 8, x + width - 12, 18):
                if rng.random() < 0.45:
                    draw.rectangle((wx, wy, wx + 8, wy + 10), fill=(255, 210, 110))
        x += width + 6
    draw.ellipse((size * 0.75, size * 0.08, size * 0.88, size * 0.21), fill=(240, 240, 220))
    return image


def draw_cocktail(size: int) -> Image.Image:
    image = vertical_gradient(size, (60, 20, 50), (15, 10, 25))
    draw = ImageDraw.Draw(image)
    center = size / 2
    draw.polygon([(center - 140, size * 0.25), (center + 140, size * 0.25), (center, size * 0.55)], fill=(240, 90, 120))
    draw.line((center, size * 0.55, center, size * 0.8), fill=(230, 230, 240), width=10)
    draw.ellipse((center - 70, size * 0.78, center + 70, size * 0.84), fill=(230, 230, 240))
    draw.ellipse((center + 40, size * 0.2, center + 90, size * 0.27), fill=(130, 200, 90))
    draw.line((center - 60, size * 0.1, center + 20, size * 0.4), fill=(250, 220, 120), width=8)
    return image


def draw_cigar(size: int) -> Image.Image:
    image = vertical_gradient(size, (70, 45, 30), (20, 12, 8))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((size * 0.15, size * 0.5, size * 0.85, size * 0.6), radius=24, fill=(140, 85, 45))
    draw.rectangle((size * 0.55, size * 0.5, size * 0.63, size * 0.6), fill=(200, 40, 40))
    draw.ellipse((size * 0.8, size * 0.5, size * 0.88, size * 0.6), fill=(255, 120, 40))
    for index in range(4):
        draw.arc((size * 0.78, size * (0.18 + index * 0.07), size * 0.95, size * (0.35 + index * 0.07)), 200, 340, fill=(200, 200, 200), width=4)
    return image


SCENES = {
    "sunset": draw_sunset,
    "ocean": draw_ocean,
    "city": draw_city,
    "cocktail": draw_cocktail,
    "cigar": draw_cigar,
}


def render_scene(scene: str, size: int = IMAGE_SIZE) -> Image.Image:
    return SCENES[scene](size)


def blurred_data_uri(image: Image.Image, radius: int = BLUR_RADIUS) -> str:
    buffer = io.BytesIO()
    image.resize((image.width // 4, image.height // 4)).filter(ImageFilter.GaussianBlur(radius / 4)).save(buffer, format="JPEG", quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def format_count(value: int) -> str:
    return f"{value / 1000:.1f}K".replace(".0K", "K") if value >= 10000 else f"{value:,}"
