"""Build the evaluation question set for the NCERT Class 12 Biology sample chapters.

    python scripts/build_eval_dataset.py      (from backend/)

Each answerable question carries one or more short *evidence* quotes copied from the textbook.
Instead of typing page numbers by hand, the script finds every quote in the parsed PDF and
records the page(s) it appears on, so the labels can't drift from the document; a quote that
isn't found stops the build. Unanswerable questions have no evidence: the right response is a
refusal. Output: ../eval/datasets/ncert_biology.jsonl

To review the set, read the questions with their evidence in the JSONL file. To add a
question, add an entry below and re-run.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.ingestion.parser import PyMuPdfParser  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "data" / "class_12" / "biology"
OUTPUT = REPO / "eval" / "datasets" / "ncert_biology.jsonl"

ECO = "12. Ecosystem.pdf"
EVO = "6. Evolution.pdf"

# (id, document, question, [evidence quotes], reference answer)
ANSWERABLE = [
    # --- Ecosystem ------------------------------------------------------------------------
    (
        "eco-01",
        ECO,
        "What are the two main structural features of an ecosystem?",
        [
            "Species composition and stratification are the two main structural features",
            "gives its species composition",
        ],
        "Species composition and stratification.",
    ),
    (
        "eco-02",
        ECO,
        "What is meant by stratification in an ecosystem?",
        ["Vertical distribution of different species occupying different levels is called stratification"],
        "The vertical distribution of species at different levels, e.g. trees, then shrubs, then herbs and grasses.",
    ),
    (
        "eco-03",
        ECO,
        "Name the four functional aspects of an ecosystem.",
        [
            "(i) Productivity; (ii) Decomposition; (iii) Energy flow; and (iv) Nutrient cycling",
            "Productivity, decomposition, energy flow, and nutrient cycling are the four important components",
        ],
        "Productivity, decomposition, energy flow and nutrient cycling.",
    ),
    (
        "eco-04",
        ECO,
        "How is primary production defined?",
        [
            "Primary production is defined as the amount of biomass or organic matter produced per unit area over a time period"
        ],
        "The amount of biomass or organic matter produced per unit area over a time period by plants during photosynthesis.",
    ),
    (
        "eco-05",
        ECO,
        "In which units is primary productivity expressed?",
        ["It is expressed in terms of weight (gm–2) or energy (kcal m–2)"],
        "As weight (g m⁻²) or energy (kcal m⁻²), or per unit time as productivity.",
    ),
    (
        "eco-06",
        ECO,
        "How is net primary productivity related to gross primary productivity?",
        ["GPP – R = NPP"],
        "NPP = GPP minus respiration losses (R).",
    ),
    (
        "eco-07",
        ECO,
        "What is secondary productivity?",
        ["Secondary productivity is defined as the rate of formation of new organic matter by consumers"],
        "The rate of formation of new organic matter by consumers.",
    ),
    (
        "eco-08",
        ECO,
        "Why do people call the earthworm a friend of farmers?",
        ["the earthworm being referred to as the farmer"],
        "It helps break down complex organic matter and loosens the soil.",
    ),
    (
        "eco-09",
        ECO,
        "What are the steps involved in decomposition?",
        ["fragmentation, leaching, catabolism, humification and mineralisation"],
        "Fragmentation, leaching, catabolism, humification and mineralisation.",
    ),
    (
        "eco-10",
        ECO,
        "What happens to nutrients during leaching?",
        ["By the process of leaching, water-soluble inorganic nutrients go down into the soil horizon"],
        "Water-soluble inorganic nutrients go down into the soil and are precipitated as unavailable salts.",
    ),
    (
        "eco-11",
        ECO,
        "What is catabolism in the context of decomposition?",
        ["This process is called as catabolism"],
        "Bacterial and fungal enzymes degrade detritus into simpler inorganic substances.",
    ),
    (
        "eco-12",
        ECO,
        "What is humus and why does it matter?",
        ["substance called humus that is highly resistant to microbial action"],
        "A dark amorphous substance, highly resistant to microbial action, that decomposes very slowly and acts as a nutrient reservoir.",
    ),
    (
        "eco-13",
        ECO,
        "Which factors control how fast decomposition happens?",
        ["The rate of decomposition is controlled by chemical composition of detritus and climatic factors"],
        "The chemical composition of the detritus and climatic factors such as temperature and moisture.",
    ),
    (
        "eco-14",
        ECO,
        "What fraction of incoming sunlight is photosynthetically active radiation?",
        ["less than 50 per cent of it is photosynthetically active radiation"],
        "Less than 50 per cent.",
    ),
    (
        "eco-15",
        ECO,
        "How much of the PAR do plants actually capture?",
        ["Plants capture only 2-10 per cent of the PAR"],
        "Only 2–10 per cent.",
    ),
    (
        "eco-16",
        ECO,
        "Which organisms are the major producers on land?",
        ["In a terrestrial ecosystem, major producers are herbaceous and woody plants"],
        "Herbaceous and woody plants.",
    ),
    ("eco-17", ECO, "Give an example of a simple grazing food chain.", ["Grass Goat Man"], "Grass → goat → man."),
    (
        "eco-18",
        ECO,
        "What does the detritus food chain begin with?",
        ["The detritus food chain (DFC) begins with dead organic matter"],
        "Dead organic matter.",
    ),
    (
        "eco-19",
        ECO,
        "What are saprotrophs?",
        ["These are also known as saprotrophs"],
        "Decomposers (mainly fungi and bacteria) that get energy and nutrients by degrading dead organic matter.",
    ),
    (
        "eco-20",
        ECO,
        "On land, does more energy flow through the grazing or the detritus food chain?",
        ["in a terrestrial ecosystem, a much larger fraction of energy flows through the detritus food chain"],
        "Through the detritus food chain.",
    ),
    (
        "eco-21",
        ECO,
        "What is the standing crop of a trophic level?",
        ["The standing crop is measured as the mass of living organisms"],
        "The mass of living material at a trophic level at a particular time, measured as biomass or number per unit area.",
    ),
    (
        "eco-22",
        ECO,
        "Why are grazing food chains limited to only a few trophic levels?",
        ["only 10 per cent of the energy is transferred to each trophic level"],
        "Because of the 10 per cent law: only about 10% of energy passes to each next trophic level.",
    ),
    (
        "eco-23",
        ECO,
        "What does the base of an ecological pyramid represent?",
        ["The base of each pyramid represents the producers or the first trophic level"],
        "The producers, i.e. the first trophic level.",
    ),
    (
        "eco-24",
        ECO,
        "Why can an energy pyramid never be inverted?",
        ["Pyramid of energy is always upright, can never be inverted"],
        "Because some energy is always lost as heat at each transfer between trophic levels.",
    ),
    (
        "eco-25",
        ECO,
        "Why is the pyramid of biomass in the sea usually inverted?",
        [
            "pyramid of biomass in sea is generally inverted because the biomass of fishes far exceeds that of phytoplankton"
        ],
        "Because the biomass of fishes far exceeds that of phytoplankton.",
    ),
    (
        "eco-26",
        ECO,
        "What share of available sunlight do primary producers turn into NPP?",
        ["primary producers convert only 1% of the energy in the sunlight"],
        "Only about 1%.",
    ),
    (
        "eco-27",
        ECO,
        "What are the limitations of ecological pyramids?",
        ["limitations of ecological pyramids"],
        "They ignore species at two or more trophic levels, assume a simple food chain, and leave out saprophytes.",
    ),
    # --- Evolution -----------------------------------------------------------------------
    (
        "evo-01",
        EVO,
        "How old is the universe thought to be?",
        ["almost 20 billion years old"],
        "Almost 20 billion years.",
    ),
    (
        "evo-02",
        EVO,
        "What does the Big Bang theory try to explain?",
        ["The Big Bang theory attempts to explain to us the origin of universe"],
        "The origin of the universe, as a single huge explosion.",
    ),
    (
        "evo-03",
        EVO,
        "What is the idea of panspermia?",
        ["units of life called spores were transferred to different planets"],
        "That units of life called spores were transferred to different planets, including earth.",
    ),
    (
        "evo-04",
        EVO,
        "What did Oparin and Haldane propose about how life began?",
        ["Oparin of Russia and Haldane of England proposed"],
        "That the first life came from pre-existing non-living organic molecules, preceded by chemical evolution.",
    ),
    (
        "evo-05",
        EVO,
        "What did S.L. Miller do in 1953?",
        ["In 1953, S.L. Miller, an American scientist created similar conditions in a laboratory scale"],
        "Recreated early-earth conditions in the lab with electric discharge in CH4, H2, NH3 and water, and obtained amino acids.",
    ),
    (
        "evo-06",
        EVO,
        "When might the first non-cellular forms of life have originated?",
        ["could have originated 3 billion years back"],
        "About 3 billion years ago.",
    ),
    (
        "evo-07",
        EVO,
        "When did the first cellular life forms appear on earth?",
        [
            "did not possibly originate till about 2000 million years ago",
            "About 2000 million years ago (mya) the first cellular forms of life appeared",
        ],
        "About 2000 million years ago.",
    ),
    (
        "evo-08",
        EVO,
        "What does the theory of special creation state?",
        ["theory of special creation. This theory has three connotations"],
        "That all species were created as such, diversity has always been the same, and earth is about 4000 years old.",
    ),
    (
        "evo-09",
        EVO,
        "What are fossils?",
        ["Fossils are remains of hard parts of life-forms found in rocks"],
        "Remains of hard parts of life forms found in rocks.",
    ),
    (
        "evo-10",
        EVO,
        "Who disproved Ernst Heckel's embryological evidence for evolution?",
        ["careful study performed by Karl Ernst von Baer"],
        "Karl Ernst von Baer.",
    ),
    (
        "evo-11",
        EVO,
        "Which mammals share a similar pattern of forelimb bones?",
        ["whales, bats, Cheetah and human (all mammals) share similarities in the pattern of bones of forelimbs"],
        "Whales, bats, cheetahs and humans.",
    ),
    (
        "evo-12",
        EVO,
        "Give an example of homologous structures in plants.",
        ["the thorn and tendrils of Bougainvillea and Cucurbita represent homology"],
        "The thorn of Bougainvillea and the tendrils of Cucurbita.",
    ),
    (
        "evo-13",
        EVO,
        "Why are butterfly wings and bird wings called analogous?",
        ["Wings of butterfly and of birds look alike"],
        "They perform the same function but are not anatomically similar structures.",
    ),
    (
        "evo-14",
        EVO,
        "Give two more examples of analogous organs.",
        ["the eye of the octopus and of mammals or the flippers of Penguins and Dolphins"],
        "The eyes of octopus and mammals; the flippers of penguins and dolphins.",
    ),
    (
        "evo-15",
        EVO,
        "What do analogous structures result from?",
        ["analogous structures are a result of convergent evolution"],
        "Convergent evolution: different structures evolving for the same function.",
    ),
    (
        "evo-16",
        EVO,
        "How did moth populations in England change with industrialisation?",
        ["In a collection of moths made in 1850s", "During post-industrialisation period, the tree trunks became dark"],
        "Before industrialisation white-winged moths were more common; afterwards dark-winged moths became more common.",
    ),
    (
        "evo-17",
        EVO,
        "How does heavy use of pesticides show natural selection at work?",
        ["excess use of herbicides, pesticides, etc., has only resulted in selection of resistant varieties"],
        "It selects resistant varieties within a short time scale.",
    ),
    (
        "evo-18",
        EVO,
        "What did Darwin observe about finches on the Galapagos Islands?",
        [
            "Darwin went to Galapagos Islands",
            "From the original seed-eating features, many other forms with altered beaks arose",
        ],
        "Many varieties of finches with different beaks had evolved on the island from a seed-eating ancestor.",
    ),
    (
        "evo-19",
        EVO,
        "Besides finches, give an example of adaptive radiation.",
        ["Another example is Australian marsupials"],
        "Australian marsupials.",
    ),
    (
        "evo-20",
        EVO,
        "What did Lamarck think drove evolution?",
        ["a French naturalist Lamarck had said that evolution of life forms had occurred but driven by use and disuse"],
        "Use and disuse of organs, e.g. giraffes elongating their necks.",
    ),
    (
        "evo-21",
        EVO,
        "What are the two key concepts of Darwin's theory of evolution?",
        ["Branching descent and natural selection are the two key concepts"],
        "Branching descent and natural selection.",
    ),
    (
        "evo-22",
        EVO,
        "Whose work on populations may have influenced Darwin?",
        ["the work of Thomas Malthus on populations influenced Darwin"],
        "Thomas Malthus.",
    ),
    (
        "evo-23",
        EVO,
        "What is meant by saltation?",
        ["called it saltation (single step large mutation)"],
        "A single-step large mutation causing speciation.",
    ),
    (
        "evo-24",
        EVO,
        "What does the Hardy-Weinberg principle say?",
        [
            "This principle says that allele frequencies in a population are stable and is constant from generation to generation"
        ],
        "Allele frequencies in a population are stable and constant from generation to generation.",
    ),
    (
        "evo-25",
        EVO,
        "Which factors disturb Hardy-Weinberg equilibrium?",
        ["Five factors are known to affect Hardy-Weinberg equilibrium"],
        "Gene migration (gene flow), genetic drift, mutation, genetic recombination and natural selection.",
    ),
    (
        "evo-26",
        EVO,
        "What is the founder effect?",
        ["the effect is called founder effect"],
        "When a drifted population with changed allele frequencies becomes the founders of a new species.",
    ),
    (
        "evo-27",
        EVO,
        "Why was the Coelacanth catch in South Africa surprising?",
        ["happened to be a Coelacanth which was thought to be extinct"],
        "It was thought to be extinct.",
    ),
    (
        "evo-28",
        EVO,
        "What were the earliest mammals like?",
        ["The first mammals were like shrews"],
        "Like shrews, with small-sized fossils.",
    ),
    (
        "evo-29",
        EVO,
        "Which primates lived around 15 million years ago?",
        ["About 15 mya, primates called Dryopithecus and Ramapithecus were existing"],
        "Dryopithecus and Ramapithecus.",
    ),
    (
        "evo-30",
        EVO,
        "What was the brain capacity of Homo habilis?",
        ["The brain capacities were between 650-800cc"],
        "Between 650 and 800 cc.",
    ),
    (
        "evo-31",
        EVO,
        "How large was the Neanderthal man's brain?",
        ["The Neanderthal man with a brain size of 1400cc"],
        "About 1400 cc.",
    ),
]

# Questions these chapters can't answer: the right response is "not in your documents".
UNANSWERABLE = [
    ("none-01", "Who won the 2011 cricket world cup?"),
    ("none-02", "What is the capital city of Australia?"),
    ("none-03", "Explain the steps of the Krebs cycle."),
    ("none-04", "What is Newton's second law of motion?"),
    ("none-05", "How do the kidneys filter blood?"),
    ("none-06", "Who wrote the play Hamlet?"),
    ("none-07", "What is the speed of light in a vacuum?"),
    ("none-08", "How do vaccines train the immune system?"),
    ("none-09", "What is the chemical formula of table salt?"),
    ("none-10", "Who proposed the theory of continental drift?"),
]


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def page_index(path: Path) -> tuple[str, list[tuple[int, int, int]]]:
    """The whole document as one string, plus (start, end, page) spans, so a quote that runs
    across a page break is still found and credited to both pages."""
    parsed = PyMuPdfParser().parse(path)
    text, spans = "", []
    for page in parsed.pages:
        chunk = normalise(" ".join(page.paragraphs))
        start = len(text) + (1 if text else 0)
        text = f"{text} {chunk}" if text else chunk
        spans.append((start, len(text), page.number))
    return text, spans


def pages_for(quote: str, text: str, spans: list[tuple[int, int, int]]) -> set[int]:
    needle = normalise(quote)
    pages: set[int] = set()
    for match in re.finditer(re.escape(needle), text):
        pages |= {p for s, e, p in spans if s < match.end() and match.start() < e}
    return pages


def main() -> None:
    indexes = {doc: page_index(DATA_DIR / doc) for doc in (ECO, EVO)}
    items, problems = [], []
    for qid, doc, question, quotes, reference in ANSWERABLE:
        text, spans = indexes[doc]
        pages: set[int] = set()
        for quote in quotes:
            found = pages_for(quote, text, spans)
            if not found:
                problems.append(f"{qid}: evidence not found in {doc}: {quote!r}")
            pages |= found
        items.append(
            {
                "id": qid,
                "question": question,
                "answerable": True,
                "relevant": [{"document": doc, "pages": sorted(pages)}],
                "evidence": quotes,
                "reference_answer": reference,
            }
        )
    for qid, question in UNANSWERABLE:
        items.append(
            {
                "id": qid,
                "question": question,
                "answerable": False,
                "relevant": [],
                "evidence": [],
                "reference_answer": None,
            }
        )

    if problems:
        raise SystemExit("Fix these before building:\n  " + "\n  ".join(problems))
    ids = [i["id"] for i in items]
    assert len(ids) == len(set(ids)), "duplicate ids"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items), encoding="utf-8")
    answerable = sum(1 for i in items if i["answerable"])
    print(f"Wrote {len(items)} questions ({answerable} answerable, {len(items) - answerable} unanswerable) to {OUTPUT}")


if __name__ == "__main__":
    main()
