"""Reference-only mode. Return cited excerpts, never turn text matches into prescriptions."""
import re

from api.knowledge.guard import DOSE
from api.knowledge.search import chapters, clinical_titles
from api.knowledge.verify import _words

# Search terms for common reference chapters. Each displayed finding must also
# occur in the retrieved chapter. These are search shortcuts, not probabilities.
TOPICS = [
    (r"\bcough(?:ing)?\b", "Acute Bronchitis"),
    (r"\b(?:fever|febrile|chills)\b.*\b(?:cough|sore throat)\b|\b(?:cough|sore throat)\b.*\b(?:fever|chills)\b", "Influenza"),
    (r"\b(?:dyspnea|difficulty breathing|crackles|consolidation|shortness of breath)\b", "Community-Acquired Pneumonia"),
    (r"\b(?:sore throat|pharyngitis)\b", "Acute Pharyngitis"),
    (r"\b(?:wheezing|wheeze|asthma)\b", "Asthma"),
    (r"\b(?:diarrhea|diarrhoea)\b", "Viral Gastroenteritis"),
    (r"\b(?:dysuria|urinary frequency|burning urination)\b", "Acute Cystitis"),
    (r"\b(?:polyuria|polydipsia|hyperglycemia|hba1c|frequent urination)\b", "Type 2 Diabetes"),
    (r"\b(?:photophobia|migraine|pulsating headache)\b", "Migraine Headache"),
    (r"\b(?:iron deficiency|microcytic|low ferritin)\b", "Iron Deficiency and Microcytic Hypochromic Anemia"),
    (r"\b(?:malaria|malarial)\b", "Malaria"),
    (r"\bdengue\b", "Dengue Fever"),
]
ALIASES = {"ckd": "Chronic Kidney Disease", "hiv": "HIV and AIDS", "aids": "HIV and AIDS",
           "dengue": "Dengue Fever", "typhoid": "Typhoid Fever", "heart attack": "Myocardial Infarction",
           "t2dm": "Type 2 Diabetes", "t1dm": "Type 1 Diabetes",
           "iron deficiency anemia": "Iron Deficiency and Microcytic Hypochromic Anemia",
           "atypical pneumonia": "Atypical Bacterial Pneumonia", "cap": "Community-Acquired Pneumonia",
           "community acquired pneumonia": "Community-Acquired Pneumonia", "type 2 diabetes mellitus": "Type 2 Diabetes",
           "flu": "Influenza"}
GENERIC = set("day week high low degree history little mild severe pain report normal result year old test today".split())


def chapter(name):
    name = name.strip()
    if name.casefold() in clinical_titles():
        return clinical_titles()[name.casefold()]
    name = re.split(r"\s*\(e\.g\.", name, flags=re.I)[0].strip()
    return ALIASES.get(name.lower(), name)


def positive_findings(findings):
    return re.sub(r"\b(?:no|denies|without|negative for)\s+[^.,;\n]+", " ", findings, flags=re.I)


def topics(findings):
    text = positive_findings(findings)
    return [title for pattern, title in TOPICS if re.search(pattern, text, re.I)]


def sentences(hit):
    text = hit["text"].removeprefix(hit["section"]).strip()
    for sentence in re.split(r"(?<=[.!?])(?:\[\d+\])*\s+", text):
        if 30 <= len(sentence) <= 430 and not DOSE.search(sentence) and sentence.endswith((".", "!", "?")):
            yield sentence


def matching_chapters(names, findings):
    terms = _words(positive_findings(findings)) - GENERIC
    titles = list(dict.fromkeys(chapter(n) for n in names))
    hits = chapters(titles, "History and Physical")
    for title in titles:
        choices = [(len(terms & _words(line)), hit, line) for hit in hits if hit["title"].lower() == title.lower()
                   for line in sentences(hit) if terms & _words(line)]
        if choices:
            _, hit, line = max(choices, key=lambda item: item[0])
            yield hit, line


TEST_WORDS = re.compile(r"\b(?:test(?:ing|s)?|diagnos\w*|assay\w*|pcr|imaging|biopsy|ultrasound|radiograph\w*|x-ray|mri|ct|culture\w*|serolog\w*|microscopy|laboratory|urinalysis|glucose|hba1c|blood count|spirometry|saturation|ecg|ekg|antibod\w*|antigen\w*)\b", re.I)


def evaluation_lines(hits):
    """Prefer specific testing language, retaining negative recommendations."""
    options = []
    for hit in hits:
        for line in sentences(hit):
            matches = TEST_WORDS.findall(line)
            if matches:
                options.append((len(set(matches)), hit, line))
    options.sort(key=lambda row: -row[0])
    return [(hit, line) for _, hit, line in options[:2]]


def requested_topic(question):
    # A new explicit topic must never inherit the previous working diagnosis.
    match = re.search(r"\b(?:for|in)\s+(.+?)\s*[?.!]*$", question, re.I)
    if not match:
        prefix = re.match(r"^(.+?)\s+(?:tests?|medicines?|medications?|treatment|investigations?)\b", question, re.I)
        if prefix:
            name = re.sub(r"^(?:suggest|recommend|which|what|give|please)\s+", "", prefix[1], flags=re.I)
            if name.casefold() in clinical_titles() or name.lower() in ALIASES:
                return name
        return None
    text = re.sub(r"^(?:a |an |the )?(?:patient with |case of )?", "", match[1], flags=re.I).strip()
    if text.lower() in {"this", "this case", "this patient", "patient", "me", "him", "her", "them"}:
        return None
    return text[:200]
