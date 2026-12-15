"""Helpers shared by the tests."""

import pymupdf
from fastapi.testclient import TestClient

SAMPLE_SENTENCES = [
    "Photosynthesis converts light energy into chemical energy stored in glucose.",
    "Chlorophyll in the thylakoid membranes absorbs mostly red and blue light.",
    "The Calvin cycle fixes carbon dioxide using ATP and NADPH from the light reactions.",
    "Natural selection acts on heritable variation within a population over generations.",
    "Adaptive radiation produces many species from a common ancestor in a new habitat.",
    "Energy flow through an ecosystem is unidirectional, from producers to consumers.",
]


def make_pdf(
    pages: int = 1,
    password: str | None = None,
    marker: str = "",
    text: bool = True,
    header: str | None = None,
    sentences_per_page: int = 12,
) -> bytes:
    """A real PDF built with PyMuPDF. `marker` makes otherwise-identical files hash differently;
    `header` adds a running header and page-number footer to every page; `text=False` gives
    pages with no text layer, like a scanned document."""
    doc = pymupdf.open()
    for number in range(1, pages + 1):
        page = doc.new_page(width=595, height=842)
        if header:
            page.insert_text((72, 40), header, fontsize=9)
            page.insert_text((290, 815), str(100 + number), fontsize=9)
        if text:
            body = " ".join(
                f"{SAMPLE_SENTENCES[(number + i) % len(SAMPLE_SENTENCES)]}" for i in range(sentences_per_page)
            )
            page.insert_textbox(pymupdf.Rect(72, 72, 523, 780), f"Page {number}. {marker} {body}", fontsize=11)
        else:
            page.draw_rect(pymupdf.Rect(72, 72, 300, 300), fill=(0.5, 0.5, 0.5))
    if marker:
        doc.set_metadata({"subject": marker})
    kwargs = {}
    if password:
        kwargs = {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "user_pw": password, "owner_pw": password + "-owner"}
    data = doc.tobytes(**kwargs)
    doc.close()
    return data


TOPIC_PAGES = [
    "Photosynthesis takes place in the chloroplast. The light reactions split water and release "
    "oxygen. The Calvin cycle then fixes carbon dioxide into sugar using ATP and NADPH. Rubisco is the "
    "enzyme that captures carbon dioxide in the Calvin cycle.",
    "Charles Darwin proposed natural selection after his voyage on HMS Beagle. Finches on the Galapagos "
    "islands showed adaptive radiation, with beaks suited to different foods. Fossils and homologous "
    "organs are evidence for evolution.",
    "In an ecosystem, energy flows from producers to herbivores to carnivores. The detritus food chain "
    "begins with dead organic matter broken down by decomposers such as fungi and bacteria. Only about "
    "ten percent of energy passes to the next trophic level.",
    "The human heart has four chambers. Deoxygenated blood returns to the right atrium and is pumped "
    "to the lungs by the right ventricle. The sinoatrial node sets the rhythm of each heartbeat.",
]


def make_topic_pdf(pages: list[str] | None = None, marker: str = "") -> bytes:
    """A PDF whose pages each cover one distinct topic, so search results can be checked by page."""
    doc = pymupdf.open()
    for text in pages or TOPIC_PAGES:
        page = doc.new_page(width=595, height=842)
        page.insert_textbox(pymupdf.Rect(72, 72, 523, 780), text, fontsize=11)
    if marker:
        doc.set_metadata({"subject": marker})
    data = doc.tobytes()
    doc.close()
    return data


def register(client: TestClient, email: str, password: str = "correct-horse-battery") -> dict:
    resp = client.post("/api/auth/register", json={"email": email, "password": password})
    assert resp.status_code == 201, resp.text
    return resp.json()


def login(client: TestClient, email: str, password: str = "correct-horse-battery") -> dict[str, str]:
    resp = client.post("/api/auth/login", data={"username": email, "password": password})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def user_headers(client: TestClient, email: str) -> dict[str, str]:
    register(client, email)
    return login(client, email)


def upload(client: TestClient, headers: dict, content: bytes, filename: str = "notes.pdf", **form):
    return client.post(
        "/api/documents/upload",
        headers=headers,
        files={"file": (filename, content, "application/pdf")},
        data=form,
    )
