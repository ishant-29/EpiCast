"""
Extract outbreak data from 2025 IDSP weekly PDF reports.
Adapted from extract_2009.py with 2025-specific layout handling.
Outputs: idsp_2025_outbreaks.csv
"""

import os
import re
import csv
import pdfplumber
from datetime import datetime

PDF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "idsp", "2025")
OUTPUT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "idsp_2025_outbreaks_v5.csv")

COLUMNS = ["year", "week", "state", "district", "disease", "cases", "deaths",
           "start_date", "report_date", "status", "comments"]

# ── helpers ──────────────────────────────────────────────────────────

def clean(text):
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def parse_date(raw):
    raw = clean(raw)
    if not raw:
        return ""
    if len(raw) > 20:
        return ""
    raw = re.sub(r"\.\.+", ".", raw)
    for fmt in ("%d.%m.%y", "%d.%m.%Y", "%d/%m/%y", "%d/%m/%Y",
                "%d-%m-%y", "%d-%m-%Y"):
        try:
            result = datetime.strptime(raw, fmt).strftime("%Y-%m-%d")
            if DATE_PATTERN.match(result):
                return result
        except ValueError:
            continue
    cleaned = raw.replace("\u00c6", "'")
    for fmt in ("%b '%y", "%b-%y", "%B '%y", "%B-%y"):
        try:
            result = datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d")
            if DATE_PATTERN.match(result):
                return result
        except ValueError:
            continue
    return ""


def extract_week_info(pdf):
    """Extract week number and year from page 1 heading."""
    for pg in pdf.pages[:2]:
        text = pg.extract_text() or ""
        for line in text.split('\n')[:20]:
            # Standard: "52nd Week (date range) 2025" or "1st Week, 2025"
            m = re.search(r'(\d+)\s*(?:th|st|nd|rd)?\s*[Ww]eek\s*\(([^)]+)\)\s*(\d{4})', line)
            if m:
                return m.group(1), m.group(3)
            m_alt = re.search(r'(\d+)\s*(?:th|st|nd|rd)?\s*[Ww]eek,?\s*(\d{4})', line, re.IGNORECASE)
            if m_alt:
                return m_alt.group(1), m_alt.group(2)
            # Spaced digits: "5 2nd Week" or "4 4th Week" or "1 4 Week"  
            m_spaced = re.search(r'(\d)\s+(\d+)\s*(?:th|st|nd|rd)?\s*[Ww]eek', line)
            if m_spaced:
                week_num = m_spaced.group(1) + m_spaced.group(2)
                return week_num, "2025"
            # Fallback: "in the 52nd week" 
            m_in = re.search(r'in the (\d+)\s*(?:th|st|nd|rd)?\s*week', line, re.IGNORECASE)
            if m_in:
                return m_in.group(1), "2025"
    return "", ""


def strip_roman_prefix(disease):
    disease = clean(disease)
    # Strip roman numerals ONLY if followed by a dot, parenthesis, or space
    disease = re.sub(r"^[ivxlcdm]+(?:[\.\)]\s*|\s+)", "", disease, flags=re.IGNORECASE)
    disease = re.sub(r"^\?\s*", "", disease)
    if disease.startswith("."):
        disease = disease[1:].strip()
    if disease.endswith("?"):
        disease = disease[:-1].strip()
    return disease.strip()


def split_cases_deaths(cell):
    cell = clean(cell).replace("*", "").strip()
    if "/" in cell:
        parts = cell.split("/")
        return parts[0].strip(), parts[1].strip()
    return cell, ""


INDIAN_STATES = {
    "andhra pradesh", "arunachal pradesh", "assam", "bihar", "chhattisgarh",
    "goa", "gujarat", "haryana", "himachal pradesh", "jharkhand", "karnataka",
    "kerala", "madhya pradesh", "maharashtra", "manipur", "meghalaya",
    "mizoram", "nagaland", "orissa", "odisha", "punjab", "rajasthan",
    "sikkim", "tamil nadu", "telangana", "tripura", "uttar pradesh",
    "uttarakhand", "uttaranchal", "west bengal",
    "andaman and nicobar islands", "chandigarh", "dadra and nagar haveli",
    "daman and diu", "daman & diu", "delhi", "lakshadweep", "puducherry",
    "pondicherry", "jammu and kashmir", "jammu & kashmir", "jammu& kashmir", "ladakh",
    "south goa", "north goa", "maharasht ra", "maahrashtra", "madhya",
    "tami nadu", "tamilnadu",
}

KNOWN_DISTRICTS = {
    "alappuzha", "almora", "banwara", "barielly", "bareilly", "belgaum",
    "bellary", "bijapur", "bilaspur", "chamarajnagar", "chamba", "chitradurga",
    "churu", "dausa", "davangere", "dharwad", "east khasi hills", "hardoi",
    "howrah", "idukki", "jaintia hills", "koppal", "kozhikode", "ludhiana",
    "mallapuram", "munger", "nellore", "panchkula", "palamu", "pilibhit",
    "prakasam", "rudraprayag", "sagar", "salem", "seoni", "shillong",
    "sivasagar", "sonitpur", "south24 parganas", "surendranagar",
    "theni", "ujjain", "umaria", "vadodara", "wayanad", "west khasi hills",
    "araria", "ghazipur", "maharajganj", "kottayam", "kannur",
    "purba medinipur", "dhalai", "south tripura", "karbi anglong",
    "ahmedabad", "mahbubnagar", "gadchiroli", "janjgir", "nadia",
    "nagpur", "raigarh", "rohtas", "south 24 parganas", "hf", "alda", "malda",
    "darbhanga", "ernakulam", "sangli", "churachandpur", "karauli", "siang",
    "east imphal", "murshidabad",
    "ahmednagar", "aurangabad", "mumbai", "pune", "yavatmal",
    "bengaluru urban", "kalburgi", "gurugram", "hoshiarpur", "jaipur",
    "kanchipurum", "leh", "thrissur", "allapuzha", "kannur", "kottayam", "idukki",
    "east delhi", "west delhi", "central", "north west", "kishtwar",
}

KNOWN_DISEASES = {
    "acute diarrhoeal disease", "cholera", "food poisoning",
    "food poisoning (trichinosis)", "chikungunya", "malaria", "dengue",
    "viral fever", "viral hepatitis", "viral hepatitis-a", "viral hepatitis-b",
    "viral hepatitis-e", "viral hepatitis e", "measles", "chickenpox",
    "diphtheria", "anthrax", "cutaneous anthrax", "japanese encephalitis",
    "acute encephalitis syndrome", "acute encephalitis syndrome (je)", "acute encephalitis syndrome (chandipura virus)",
    "leptospirosis", "rubella", "mumps", "fever", "acute respiratory infection",
    "enteric fever", "gas poisoning", "rickettsial scrub typhus",
    "hepatitis", "hepatitis a", "hepatitis e", "typhoid", "dysentery",
    "jaundice", "pneumonia", "meningitis", "h1n1", "swine flu",
    "measles & rubella", "kala-azar", "kalazar", "pertussis",
    "epidemic dropsy", "fever of unknown origin (puo)", "brucellosis", "chandipura virus",
    "food (alcohol) poisoning", "viral fever? (dengue/chikungunya?)",
    "viral fever? (dengue/chikungu nya?)",
    "alcohol poisoning", "food poisoning (staphylococcus)",
    "viral fever (dengue/chikungunya)", "viral fever (dengue?)",
    "acute", "aes", "aes (je)", "aes / je", "aes/je", "acute diarrhoeal",
    "acute diarrhoeal disease (shigellosis)", "acute encephalitis syndrome (japanese encephalitis)",
    "acute respiratory illness", "bacillary dysentery", "chikungunya/ dengue",
    "cutaneous", "dengue/ chikungunya", "fever (puo)", "food", "kala azaar",
    "meningococcal meningitis", "scrub typhus", "viral", "viral hepatitis c",
    "viral hepatitis û a", "viral hepatitis û e", "viral hepatitis ûa",
    "viral fever (chikungunya?)", "viral fever (leptospirosis / chikungunya?)",
    "viral fever (leptospirosis?)", "viral fever (suspected dengue/chik ungunya)",
    "vii.measles", "viii.kala-azar", "a cute diarrhoeal disease", "afp", "dengue/leptospirosis",
    "acute dairrhoeal disease", "acute diarrh2oeal disease", "acute diarrhoeal diseases",
    "acute encephalitic syndrome", "acute febrile illness", "acute flaccid paralysis",
    "acute meningitis", "acute viral hepatitis", "acute viral hepatitis e",
    "amoebic dysentry", "chicken pox", "chikungun ya", "chikunguny a",
    "cremian- congo hemorrhagic fever", "crimean- congo hemorrhagic fever",
    "crimean- congo hemorrhagic fever (cchf)", "dysentry", "dysentry (shigella)",
    "encephalitis", "food (mushroom) poisoning", "food posioning", "hepatitis ûa",
    "kalaazar", "kalazaar", "kyasanur forest disease", "leptospiro sis",
    "malaria / leptospirosis", "shigella dysentery", "sub-cutaneous worm",
    "viral encephalitis", "viral hepatitis (b & c)", "viral hepatitis -a",
    "viral hepatitis a & e", "viral hepatitis- e", "viral infection ?",
    "vitamin a overdosage", "xlivacute diarrhoeal disease", "crimean-congo hemorrhagic fever",
    "dengue/chikungunya", "viral hepatitis-a", "viral hepatitis-e", "castor seed poisoning", "methanol poisoning", "hand, foot and mouth disease", "influenza a", "influenza b",
    "dengue/rickettsial scrub typhus", "h3n2", "measles/chickenpox", "paederus dermatitis", "primary amoebic meningo encephalitis", "rickettsial scrub typhus/chikungunya", "rickettsial scrub typhus/dengue", "typhus fever", "viral conjunctivitis",
    "chickenpox/mumps", "filariasis", "influenza type b", "leptospirosis/dengue/rickettsial scrub typhus", "melioidosis", "enteric fever/rickettsial scrub typhus/dengue", "zika virus disease",
    "dengue/japanese encephalitis", "leptospirosis/chikungunya", "neonatal tetanus", "nipah virus",
    "enteric fever/chikungunya", "leptospirosis/rickettsial scrub typhus", "trypanosomiasis", "viral hepatitis/leptospirosis",
    "covid-19", "covid19", "bhc poisoning", "jatropha poisoning", "shigella sonnei",
    "suspected epidemic dropsy", "suspected poisoning", "leptospirosis and scrub typhus",
    "kyassanur forest disease", "hepatitis a (suspected)", "acute diarrhoeal diarrhoea",
    "crimean congo haemorrhagi c fever",
    "convulsions of unknown cause", "dengue chikungunya", "dog bite",
    "enteric fever (typhoid)", "fever with rashes", "fever/dengue",
    "gastroenterit is", "gastroenteritis", "hand foot and mouth disease (hfmd)",
    "malaria/ dengue", "measles rubella", "measles rubella (provisional)",
    "mumps (provisional)", "provisional food poisoning", "rabies",
    "scrub", "scrub typhus dengue leptospirosis", "suspected japanese encephalitis",
    "typhoid (enteric fever)", "visceral leishmaniosis", "zika",
    "fever with rash",
    "rickettsial scrub typhus/dengue/leptospirosis",
    "acute diarrheal disease (norovirus)", "acute gastro- enteritis",
    "acute meningoence phalitis (naegleria fowleri)", "allergic conjunctivitis",
    "chemical gas poisoning", "cutaneous leishmaniasis", "cutaneous leishmaniosis",
    "dengue & scrub typhus", "dengue & scrub typhus", "fever & urti",
    "fever with rash (enterovirus)", "food poisoning (noro virus)",
    "human rabies", "influenza (h3n2)", "influenza a (h3n2)",
    "lymes disease", "malaria (pv)", "malaria and dengue",
    "monkey pox", "monkeypox", "noro virus", "norovirus",
    "pyrexia of unknown origin", "suspected acute viral hepatitis",
    "suspected filariasis", "suspected swine flu (h1n1)",
    "acute flaccid paralysis (epstein bar virus & human herpes virus 7)",
    "acute diarrhoeal disease (norovirus)", "acute meningoencephalitis (naegleria fowleri)",
    "food poisoning (norovirus)", "filariasis", "lyme disease",
    "fever with rash (enterovirus)",
    ". influenza a h1n1", ".acute encephalitis syndrome (?je)", "ari (h3n2)", 
    "acute diarrheal disease", "acute diarrhoeal disease late", "acute diarrhoeal disease, ?cholera", 
    "acute diarroheal disease", "acute encephalitis syndrome ( ?je)", "acute febrile illness (enteric fever?)", 
    "acute febrile illness malaria", "acute fever", "chickenp ox", "chikung unya", "chikungunya and dengue", 
    "crimean congo hemorrhagic fever", "dengue & chikungunya", "dengue &chikungunya", "dengue /leptospirosis", 
    "dengue and chikungunya", "dengue and scrub typhus", "dengue/chi kungunya", "dengue/malaria", 
    "dengue/scrub typhus", "fever/ chikungunya", "food poisoning (mushroom)", "hand foot and mouth disease", 
    "hepatitis - a", "hepatitis - e", "hepatitis a/e", "hepatitis b", "hepatitis c", "influenza a h1n1", 
    "influenza b", "japanes e encephalitis", "japanese encep halitis", "japanese encephal itis", "kfd", 
    "measles/rub ella", "mushroom poisoning", "puo", "scrub typhus/ dengue/ chikungun ya", "scrub typhus/dengue", 
    "trichinellosis", "trichinellosis ?", "viral exanthemas (multiple papulo pustular lesions)", "viral hepatitis b", 
    "viral hepatitis e&a", "xxiileptospirosis", "aes /je", "aes/j e", "acute diarrhoe al disease", 
    "acute diarrhoea l disease", "acute diarrhoeal disease and respiratory tract infection ?? viral infection", 
    "acute encephaliti s syndrome", "acute encephalitis syndrome?", "acute febrile illness ?viral fever", 
    "chicke npox", "chiku ngunya", "chikungu nya", "chikungu nya & dengue", "chikungu nya and dengue", 
    "chikungun ya + leptospiros is", "chikunguny a & dengue", "chikunguny a and dengue", "chikunguny a/dengue", 
    "choler a", "cholera?", "crimean - congo haemorr hagic fever (cchf)", "crimean congo haemorrhagic fever", 
    "crimean- congo haemorrhagic fever (cchf)", "crimean-congo haemorrhagic fever (cchf)", "dengu", "dengu e", 
    "dengue/chikung unya", "diphtheria?", "fever (chikungunya)", "fever leptospirosis?", "hand foot mouth disease", 
    "hand, foot and mouth disease", "hand, foot and mouth disease?", "hepatitis a & e", "hepatitis-a", "kala azar", 
    "leptospiros is", "lyme disease", "malari a", "malaria?", "measl es", "measles and rubella", "mump s", "pertusis", 
    "rubell a", "rubell a & measles", "scru b typhus", "suspec ted anthrax", "suspec ted anthrax?", "suspected anthrax", 
    "viral hepatitis c & b", "viral hepatitis e & a", "viral hepatitis-c", "viral hepatitis?", "xlivchikungunya", 
    "xlvichikungunya", "xxvii.fever", "xxviii.chickenp ox", "xxviii.food poisoning", "measles & rubella",
    "acute diarrheal disease (klebsiella)", "acute gastritis",
    "acute gastroenteri tis", "acute gastroenteriti s", "adeno virus",
    "adenovirus", "animal bite - dog bite", "animal bite dog bite",
    "animal bite- snake bite", "chickenpox & measles", "chikenpox",
    "cutaneous leishmaniasis (kala-azar)", "dysentery (shigella)",
    "fever of unknown cause", "fever of unknown origin",
    "food poisoning (shigella sonnie)", "hand foot mouth diseases.",
    "hepatitis a and e", "influenza h3n2", "leptospirosis & dengue",
    "others", "probable leishmaniasis", "suspected dengue fever",
    "suspected human rabies", "suspected rabies death", "tetanus",
    "nipah virus", "snake bite",
    "acute diarrhoeal disease (klebsiella)", "chickenpox/measles",
    "food poisoning (shigella)", "leptospirosis/dengue",
    "amoebic encephalitis", "influenza", "mpox", "paratyphoid",
    "primary amoebic meningo- encephalitis", "ari- influenza like illness(ili)",
    "acute encephalitic syndrome (chandipura virus)", "acute gastroenterit is",
    "acute gastroenteriti", "acute hepatitis a", "acute hepatitis b",
    "acute hepatitis-a", "food poisoning (mushroom poisoning)",
    "hand foot mouth disease (hfmd)", "only fever < 7 days",
    "poliomyelitis (vaccine- derived polio virus)", "suspected acute hepatitis",
    "acute encephalitic syndrome (suspected chpv)", "acute gastroente ritis",
    "acute gastroenterit is (norovirus)", "acute hepatitis", "acute hepatitis e",
    "rickettsial scrub typhus/leptospirosis", "enteric fever/viral hepatitis-e",
    "complicate d malaria (plasmodiu m falciparum)", "crimean- congo haemorrhagi c fever",
    "dengue & malaria (p.vivax)", "hfmd", "hmpv", "leishmaniasis", "malaria (mixed)",
    "malaria (p. vivax & p.falciparu m)", "malaria (p. vivax & p.falciparum)",
    "malaria (p.falciparu m & p.vivax)", "malaria (p.falciparum & p. vivax) & dengue",
    "malaria (p.falciparum & p.vivax)", "malaria (p.falciparum )", "malaria (p.falciparum)",
    "malaria (p.vivax & p.falciparum)", "malaria (p.vivax)", "malaria (plasmodiu m vivax)",
    "malaria (plasmodium falciparum)", "mixed malaria (plasmodiu m falciparum & plasmodiu m vivax)",
    "mpox (clade i)", "mpox (clade ii)", "mpox (clade l)", "suspecte d food poisoning",
    "suspected food poisoning (klebsiella)", "suspected food poisoning (mushroo m poisoning)",
    "suspected food poisoning (salmonella)", "suspected hfmd", "un differentiate d fever"
}

def is_known_state(name):
    return clean(name).lower().rstrip("*").strip() in INDIAN_STATES


def get_cell(row, idx):
    if idx < 0 or idx >= len(row):
        return ""
    return clean(row[idx])


# ── Layout definitions ──────────────────────────────────────────────
# The 2025 PDFs have various column counts. We map based on header analysis.
# Core fields: state, district, disease, cases, start_date, report_date, status, comments

# 9-col standard: Sr, State, District, Disease, Cases/Deaths, Start, Report, Status, Comments
LAYOUT_9 = {"state": 1, "district": 2, "disease": 3, "cases": 4,
            "start_date": 5, "report_date": 6, "status": 7, "comments": 8}

# 9-col variant B (with blank col 1): Sr, <blank>, State, District, Disease, Cases, Start, Status, Comments
LAYOUT_9B = {"state": 2, "district": 3, "disease": 4, "cases": 5,
             "start_date": 6, "report_date": -1, "status": 7, "comments": 8}

# 11-col: same as 9 but with extra empty cols after Status
LAYOUT_11 = {"state": 1, "district": 2, "disease": 3, "cases": 4,
             "start_date": 5, "report_date": 6, "status": 7, "comments": 9}

# 12-col late/follow-up: Sr, State, District, Disease, _, Cases, _, _, Start, _, Status, Comments
LAYOUT_12 = {"state": 1, "district": 2, "disease": 3, "cases": 5,
             "start_date": 8, "report_date": -1, "status": 10, "comments": 11}

# 13-col expanded: Sr, State, District, Disease, _, Cases, _, _, Start, _, Report, Status, Comments
LAYOUT_13 = {"state": 1, "district": 2, "disease": 3, "cases": 5,
             "start_date": 8, "report_date": 10, "status": 11, "comments": 12}

# 14-col: Sr, State, District, Disease, _, _, _, Cases, _, _, Start, _, Status, Comments
LAYOUT_14 = {"state": 1, "district": 2, "disease": 3, "cases": 7,
             "start_date": 10, "report_date": -1, "status": 12, "comments": 13}

# 15-col: Sr, State, District, Disease, _, Cases, _, _, Start, _, Report, Status, _, Comments, _
LAYOUT_15 = {"state": 1, "district": 2, "disease": 3, "cases": 5,
             "start_date": 8, "report_date": 10, "status": 11, "comments": 13}

# 17-col (very expanded with extra merges)
LAYOUT_17 = {"state": 1, "district": 2, "disease": 3, "cases": 7,
             "start_date": 10, "report_date": 13, "status": 14, "comments": 16}

# 2025 IHIP layouts (shifted by S.no and Unique ID)
LAYOUT_10_IHIP = {"state": 2, "district": 3, "disease": 4, "cases": 5, "deaths": 6,
                  "start_date": 7, "report_date": -1, "status": 8, "comments": 9}
LAYOUT_11_IHIP = {"state": 2, "district": 3, "disease": 4, "cases": 5, "deaths": 6,
                  "start_date": 7, "report_date": 8, "status": 9, "comments": 10}


def detect_header_layout(table, n_cols):
    """Scan header rows to find exact column positions based on keywords."""
    # Merge first 6 rows into a header map (some 2025 tables spread headers across 5+ rows)
    header_map = {}
    for ri in range(min(6, len(table))):
        for ci in range(n_cols):
            cell = clean(table[ri][ci]).lower() if ci < len(table[ri]) else ""
            if not cell:
                continue
            if ci not in header_map:
                header_map[ci] = cell
            else:
                header_map[ci] += " " + cell

    # Find key column positions
    state_col = -1
    district_col = -1
    disease_col = -1
    cases_col = -1
    deaths_col = -1
    start_col = -1
    report_col = -1
    status_col = -1
    comments_col = -1

    for ci, text in sorted(header_map.items()):
        if "state" in text and state_col < 0:
            state_col = ci
        elif "district" in text and district_col < 0:
            district_col = ci
        elif ("disease" in text or "illness" in text) and "outbreak" not in text and disease_col < 0:
            disease_col = ci
        elif "cases" in text and cases_col < 0:
            cases_col = ci
        elif "death" in text and deaths_col < 0:
            deaths_col = ci
        elif "no. of" in text:
            # "No. of" is often the top half of "No. of Cases" / "No. of Deaths"
            if cases_col < 0: 
                cases_col = ci
            elif deaths_col < 0 and ci > cases_col:
                deaths_col = ci
        elif "start" in text and start_col < 0:
            start_col = ci
        elif "reporting" in text and report_col < 0:
            report_col = ci
        elif "status" in text and status_col < 0:
            status_col = ci
        elif ("comment" in text or "action" in text) and comments_col < 0:
            comments_col = ci

    # If we found enough columns, use header-based layout
    if state_col >= 0 and district_col >= 0 and cases_col >= 0:
        return {
            "state": state_col,
            "district": district_col,
            "disease": disease_col if disease_col >= 0 else district_col + 1,
            "cases": cases_col,
            "deaths": deaths_col if deaths_col >= 0 else -1,
            "start_date": start_col if start_col >= 0 else -1,
            "report_date": report_col,
            "status": status_col if status_col >= 0 else -1,
            "comments": comments_col if comments_col >= 0 else n_cols - 1,
        }
    return None


def is_2025_unique_id(val):
    """Check if a cell value looks like a 2025 Unique ID (e.g. KN/DVA/2025/01/07)."""
    if not val:
        return False
    return bool(re.match(r'^[A-Z]{2}/', val.strip()))


def pick_layout(table):
    """Pick layout for this table based on column count + header inspection."""
    n_cols = len(table[0]) if table else 0

    # Skip tiny tables (1-5 cols are not real data tables)
    if n_cols <= 5:
        return None

    # Try header-based detection first
    header_layout = detect_header_layout(table, n_cols)
    if header_layout:
        return header_layout

    # 2025-specific: detect headerless tables where col 1 is a Unique ID or col 0 is a Unique ID
    for row in table[:3]:
        cell0 = clean(row[0]) if row and len(row) > 0 else ""
        cell1 = clean(row[1]) if row and len(row) > 1 else ""
        if is_2025_unique_id(cell0):
            # Headerless 2025 table detected (starts with Unique ID)
            if n_cols <= 12:
                return {"state": 1, "district": 2, "disease": 3, "cases": 4,
                        "deaths": 5, "start_date": 6, "report_date": 7,
                        "status": 8, "comments": n_cols - 2}
        elif is_2025_unique_id(cell1):
            # Headerless 2025 table detected (starts with S.no)
            if n_cols == 10: return LAYOUT_10_IHIP
            if n_cols == 11: return LAYOUT_11_IHIP

    # Fall back to position-based (older year formats or 2025 defaults)
    if n_cols == 10: return LAYOUT_10_IHIP
    if n_cols == 9:
        return LAYOUT_9
    if n_cols == 11:
        return LAYOUT_11_IHIP
    if n_cols == 12:
        return LAYOUT_12
    if n_cols == 13:
        return LAYOUT_13
    if n_cols == 14:
        return LAYOUT_14
    if n_cols == 15:
        return LAYOUT_15
    if n_cols == 17:
        return LAYOUT_17

    # For anything else with >= 6 cols, try header detection or skip
    return None


def is_header_or_skip(row, n_cols):
    """Should this row be skipped?"""
    joined = " ".join(clean(c) for c in row if c).lower()

    if not joined.strip():
        return True

    # Section title lines
    if any(kw in joined for kw in ("disease alerts", "disease outbreaks",
                                     "follow-up", "previous weeks")):
        if not re.search(r"\d{2}\.\d{2}\.\d{2}", joined):
            return True

    # Header rows
    header_kws = ["sr.", "sr. no", "name of state", "name of district",
                   "no. of cases", "no. of deaths", "date of start",
                   "date of reporting", "current status", "comments/ action",
                   "action taken", "disease/ illness"]
    if sum(1 for kw in header_kws if kw in joined) >= 2:
        if not re.search(r"\d{2}\.\d{2}\.\d{2}", joined):
            return True

    # Sub-header fragments
    non_empty = [clean(c) for c in row if clean(c)]
    if not non_empty:
        return True
    sub_frags = {"no. of", "cases/", "no. of cases/ deaths",
                 "deaths", "start of", "outbreak", "reporting",
                 "/ews", "* no. of", "sr.", "no.", "sr"}
    if all(c.lower() in sub_frags for c in non_empty):
        return True

    return False


# ── disease name normalization ────────────────────────────────────

DISEASE_NORMALIZE = {
    "food poisoning": "Food Poisoning",
    "viral fever": "Viral Fever",
    "viral hepatitis": "Viral Hepatitis",
    "viral hepatitis-a": "Viral Hepatitis-A",
    "viral hepatitis - a": "Viral Hepatitis-A",
    "viral hepatitis- a": "Viral Hepatitis-A",
    "viral hepatitis a": "Viral Hepatitis-A",
    "hepatitis a": "Viral Hepatitis-A",
    "viral hepatitis-e": "Viral Hepatitis-E",
    "viral hepatitis e": "Viral Hepatitis-E",
    "viral hepatitis - e": "Viral Hepatitis-E",
    "hepatitis e": "Viral Hepatitis-E",
    "viral hepatitis-b": "Viral Hepatitis-B",
    "viral hepatitis ???": "Viral Hepatitis",
    "acute diarrhoeal disease": "Acute Diarrhoeal Disease",
    "acute diarhoeal disease": "Acute Diarrhoeal Disease",
    "acute encephalitis syndrome": "Acute Encephalitis Syndrome",
    "acute encephalitis syndrome (je)": "Acute Encephalitis Syndrome (JE)",
    "acute encephalitis syndromes (je)": "Acute Encephalitis Syndrome (JE)",
    "aes (japanese encephalitis)": "Japanese Encephalitis",
    "food poisoning (?trichinosis)": "Food Poisoning (Trichinosis)",
    "rickettsial scrub typhus": "Rickettsial Scrub Typhus",
    "acute respiratory infection": "Acute Respiratory Infection",
    "cutaneous anthrax": "Cutaneous Anthrax",
    "measles & rubella": "Measles & Rubella",
    "kala-azar": "Kala-Azar",
    "kalazar": "Kala-Azar",
    "enteric fever": "Enteric Fever",
    "epidemic dropsy": "Epidemic Dropsy",
    "fever of unknown origin (puo)": "Fever of Unknown Origin (PUO)",
    "food (alcohol) poisoning": "Food (Alcohol) Poisoning",
    "viral fever? (dengue/chikungu nya?)": "Viral Fever (Dengue/Chikungunya)",
    "viral fever? (dengue/chikungunya?)": "Viral Fever (Dengue/Chikungunya)",
    "viral fever (dengue?)": "Viral Fever (Dengue?)",
    "alcohol poisoning": "Alcohol Poisoning",
    "food poisoning (staphylococcus)": "Food Poisoning (Staphylococcus)",
    "aes": "Acute Encephalitis Syndrome",
    "aes (je)": "Japanese Encephalitis",
    "aes / je": "Japanese Encephalitis",
    "aes/je": "Japanese Encephalitis",
    "acute": "Acute Diarrhoeal Disease",
    "acute diarrhoeal": "Acute Diarrhoeal Disease",
    "acute diarrhoeal disease (shigellosis)": "Acute Diarrhoeal Disease (Shigellosis)",
    "acute encephalitis syndrome (japanese encephalitis)": "Japanese Encephalitis",
    "acute respiratory illness": "Acute Respiratory Infection",
    "bacillary dysentery": "Dysentery",
    "chikungunya/ dengue": "Dengue/Chikungunya",
    "cutaneous": "Cutaneous Anthrax",
    "dengue/ chikungunya": "Dengue/Chikungunya",
    "fever (puo)": "Fever of Unknown Origin (PUO)",
    "food": "Food Poisoning",
    "kala azaar": "Kala-Azar",
    "meningococcal meningitis": "Meningitis",
    "scrub typhus": "Rickettsial Scrub Typhus",
    "viral": "Viral Fever",
    "viral hepatitis c": "Viral Hepatitis-C",
    "viral hepatitis û a": "Viral Hepatitis-A",
    "viral hepatitis û e": "Viral Hepatitis-E",
    "viral hepatitis ûa": "Viral Hepatitis-A",
    "viral fever (chikungunya?)": "Viral Fever (Chikungunya?)",
    "viral fever (leptospirosis / chikungunya?)": "Viral Fever (Leptospirosis/Chikungunya?)",
    "viral fever (leptospirosis?)": "Viral Fever (Leptospirosis?)",
    "viral fever (suspected dengue/chik ungunya)": "Viral Fever (Dengue/Chikungunya)",
    "vii.measles": "Measles",
    "viii.kala-azar": "Kala-Azar",
    "a cute diarrhoeal disease": "Acute Diarrhoeal Disease",
    "afp": "Acute Flaccid Paralysis",
    "acute dairrhoeal disease": "Acute Diarrhoeal Disease",
    "acute diarrh2oeal disease": "Acute Diarrhoeal Disease",
    "acute diarrhoeal diseases": "Acute Diarrhoeal Disease",
    "acute encephalitic syndrome": "Acute Encephalitis Syndrome",
    "acute febrile illness": "Fever of Unknown Origin (PUO)",
    "acute flaccid paralysis": "Acute Flaccid Paralysis",
    "acute meningitis": "Meningitis",
    "acute viral hepatitis": "Viral Hepatitis",
    "acute viral hepatitis e": "Viral Hepatitis-E",
    "amoebic dysentry": "Dysentery",
    "chicken pox": "Chickenpox",
    "chikungun ya": "Chikungunya",
    "chikunguny a": "Chikungunya",
    "cremian- congo hemorrhagic fever": "Crimean-Congo Hemorrhagic Fever",
    "crimean- congo hemorrhagic fever": "Crimean-Congo Hemorrhagic Fever",
    "crimean- congo hemorrhagic fever (cchf)": "Crimean-Congo Hemorrhagic Fever",
    "dysentry": "Dysentery",
    "dysentry (shigella)": "Dysentery",
    "encephalitis": "Acute Encephalitis Syndrome",
    "food (mushroom) poisoning": "Food Poisoning",
    "food posioning": "Food Poisoning",
    "hepatitis ûa": "Viral Hepatitis-A",
    "kalaazar": "Kala-Azar",
    "kalazaar": "Kala-Azar",
    "kyasanur forest disease": "Kyasanur Forest Disease",
    "leptospiro sis": "Leptospirosis",
    "malaria / leptospirosis": "Malaria",
    "shigella dysentery": "Dysentery",
    "sub-cutaneous worm": "Sub-cutaneous worm",
    "viral encephalitis": "Acute Encephalitis Syndrome",
    "viral hepatitis (b & c)": "Viral Hepatitis",
    "viral hepatitis -a": "Viral Hepatitis-A",
    "viral hepatitis a & e": "Viral Hepatitis",
    "viral hepatitis- e": "Viral Hepatitis-E",
    "viral infection ?": "Viral Fever",
    "vitamin a overdosage": "Vitamin A Overdosage",
    "xlivacute diarrhoeal disease": "Acute Diarrhoeal Disease",
    ". influenza a h1n1": "Influenza A H1N1",
    ".acute encephalitis syndrome (?je)": "Acute Encephalitis Syndrome (JE)",
    "ari (h3n2)": "Acute Respiratory Infection",
    "acute diarrheal disease": "Acute Diarrhoeal Disease",
    "acute diarrhoeal disease late": "Acute Diarrhoeal Disease",
    "acute diarrhoeal disease, ?cholera": "Cholera",
    "acute diarroheal disease": "Acute Diarrhoeal Disease",
    "acute encephalitis syndrome ( ?je)": "Acute Encephalitis Syndrome (JE)",
    "acute febrile illness (enteric fever?)": "Enteric Fever",
    "acute febrile illness malaria": "Malaria",
    "acute fever": "Viral Fever",
    "chickenp ox": "Chickenpox",
    "chikung unya": "Chikungunya",
    "chikungunya and dengue": "Dengue/Chikungunya",
    "crimean congo hemorrhagic fever": "Crimean-Congo Hemorrhagic Fever",
    "dengue & chikungunya": "Dengue/Chikungunya",
    "dengue &chikungunya": "Dengue/Chikungunya",
    "dengue /leptospirosis": "Dengue/Leptospirosis",
    "dengue and chikungunya": "Dengue/Chikungunya",
    "dengue and scrub typhus": "Dengue/Rickettsial Scrub Typhus",
    "dengue/chi kungunya": "Dengue/Chikungunya",
    "dengue/malaria": "Dengue/Malaria",
    "dengue/scrub typhus": "Dengue/Rickettsial Scrub Typhus",
    "fever/ chikungunya": "Chikungunya",
    "food poisoning (mushroom)": "Food Poisoning",
    "hand foot and mouth disease": "Hand, Foot and Mouth Disease",
    "hepatitis - a": "Viral Hepatitis-A",
    "hepatitis - e": "Viral Hepatitis-E",
    "hepatitis a/e": "Viral Hepatitis",
    "hepatitis b": "Viral Hepatitis-B",
    "hepatitis c": "Viral Hepatitis-C",
    "influenza a h1n1": "Influenza A H1N1",
    "influenza b": "Influenza B",
    "japanes e encephalitis": "Japanese Encephalitis",
    "japanese encep halitis": "Japanese Encephalitis",
    "japanese encephal itis": "Japanese Encephalitis",
    "kfd": "Kyasanur Forest Disease",
    "measles/rub ella": "Measles & Rubella",
    "mushroom poisoning": "Food Poisoning",
    "puo": "Fever of Unknown Origin (PUO)",
    "scrub typhus/ dengue/ chikungun ya": "Rickettsial Scrub Typhus/Dengue/Chikungunya",
    "scrub typhus/dengue": "Rickettsial Scrub Typhus/Dengue",
    "trichinellosis": "Trichinellosis",
    "trichinellosis ?": "Trichinellosis",
    "viral exanthemas (multiple papulo pustular lesions)": "Viral Exanthemas",
    "viral hepatitis b": "Viral Hepatitis-B",
    "viral hepatitis e&a": "Viral Hepatitis",
    "xxiileptospirosis": "Leptospirosis",
    "aes /je": "Acute Encephalitis Syndrome (JE)",
    "aes/j e": "Acute Encephalitis Syndrome (JE)",
    "acute diarrhoe al disease": "Acute Diarrhoeal Disease",
    "acute diarrhoea l disease": "Acute Diarrhoeal Disease",
    "acute diarrhoeal disease and respiratory tract infection ?? viral infection": "Acute Diarrhoeal Disease/Respiratory Infection",
    "acute encephaliti s syndrome": "Acute Encephalitis Syndrome",
    "acute encephalitis syndrome?": "Acute Encephalitis Syndrome",
    "acute febrile illness ?viral fever": "Viral Fever",
    "chicke npox": "Chickenpox",
    "chiku ngunya": "Chikungunya",
    "chikungu nya": "Chikungunya",
    "chikungu nya & dengue": "Dengue/Chikungunya",
    "chikungu nya and dengue": "Dengue/Chikungunya",
    "chikungun ya + leptospiros is": "Chikungunya/Leptospirosis",
    "chikunguny a & dengue": "Dengue/Chikungunya",
    "chikunguny a and dengue": "Dengue/Chikungunya",
    "chikunguny a/dengue": "Dengue/Chikungunya",
    "choler a": "Cholera",
    "cholera?": "Cholera",
    "crimean - congo haemorr hagic fever (cchf)": "Crimean-Congo Hemorrhagic Fever",
    "crimean congo haemorrhagic fever": "Crimean-Congo Hemorrhagic Fever",
    "crimean- congo haemorrhagic fever (cchf)": "Crimean-Congo Hemorrhagic Fever",
    "crimean-congo haemorrhagic fever (cchf)": "Crimean-Congo Hemorrhagic Fever",
    "dengu": "Dengue",
    "dengu e": "Dengue",
    "dengue/chikung unya": "Dengue/Chikungunya",
    "diphtheria?": "Diphtheria",
    "fever (chikungunya)": "Chikungunya",
    "fever leptospirosis?": "Leptospirosis",
    "hand foot mouth disease": "Hand, Foot and Mouth Disease",
    "hand, foot and mouth disease": "Hand, Foot and Mouth Disease",
    "hand, foot and mouth disease?": "Hand, Foot and Mouth Disease",
    "hepatitis a & e": "Viral Hepatitis",
    "hepatitis-a": "Viral Hepatitis-A",
    "kala azar": "Kala-Azar",
    "leptospiros is": "Leptospirosis",
    "lyme disease": "Lyme Disease",
    "malari a": "Malaria",
    "malaria?": "Malaria",
    "measl es": "Measles",
    "measles and rubella": "Measles & Rubella",
    "mump s": "Mumps",
    "pertusis": "Pertussis",
    "rubell a": "Rubella",
    "rubell a & measles": "Measles & Rubella",
    "scru b typhus": "Rickettsial Scrub Typhus",
    "suspec ted anthrax": "Anthrax",
    "suspec ted anthrax?": "Anthrax",
    "suspected anthrax": "Anthrax",
    "viral hepatitis c & b": "Viral Hepatitis",
    "viral hepatitis e & a": "Viral Hepatitis",
    "viral hepatitis-c": "Viral Hepatitis-C",
    "viral hepatitis?": "Viral Hepatitis",
    "xlivchikungunya": "Chikungunya",
    "xlvichikungunya": "Chikungunya",
    "xxvii.fever": "Fever",
    "xxviii.chickenp ox": "Chickenpox",
    "xxviii.food poisoning": "Food Poisoning",
    "acute diarroheal diseases": "Acute Diarrhoeal Disease",
    "acute encephalitis syndrome ( chandipura virus)": "Acute Encephalitis Syndrome (Chandipura Virus)",
    "acute encephelitis syndrome": "Acute Encephalitis Syndrome",
    "acute diarrhea disease": "Acute Diarrhoeal Disease",
    "acute diarrheal diseases": "Acute Diarrhoeal Disease",
    "brucellosis": "Brucellosis",
    "cchf": "Crimean-Congo Hemorrhagic Fever",
    "chandipura virus": "Chandipura Virus",
    "chickenpo x": "Chickenpox",
    "chinkungunya": "Chikungunya",
    "crimean congo haemorrhag ic fever (cchf)": "Crimean-Congo Hemorrhagic Fever",
    "dengue & chikungun ya": "Dengue/Chikungunya",
    "dengue and chikungun ya": "Dengue/Chikungunya",
    "dengue and leptospirosis": "Dengue/Leptospirosis",
    "diarrhea": "Acute Diarrhoeal Disease",
    "diarrhoea": "Acute Diarrhoeal Disease",
    "f ood poisoning": "Food Poisoning",
    "food poisioning": "Food Poisoning",
    "fever with rash": "Measles",
    "japanese encephaliti s": "Japanese Encephalitis",
    "jaundice /? viral hepatitis": "Viral Hepatitis",
    "malaria & dengue": "Dengue/Malaria",
    "mea sles": "Measles",
    "measles (provisional)": "Measles",
    "suspected food poisoning": "Food Poisoning",
    "suspected measles": "Measles",
    "trichinell a": "Trichinellosis",
    "typhoid fever": "Enteric Fever",
    "viral encephalitis (? chandipura )": "Acute Encephalitis Syndrome (Chandipura Virus)",
    "viral encephalitis (chandipura)": "Acute Encephalitis Syndrome (Chandipura Virus)",
    "viral hepatitis (a & e)": "Viral Hepatitis",
    "viral hepatitis a &e": "Viral Hepatitis",
    "viiacute diarrheal diseases": "Acute Diarrhoeal Disease",
    "chikungunya & dengue": "Dengue/Chikungunya",
    "dengue/leptospirosis": "Dengue/Leptospirosis",
    "add": "Acute Diarrhoeal Disease",
    "acute ge": "Acute Diarrhoeal Disease",
    "acute gastro enteritis": "Acute Diarrhoeal Disease",
    "acute gastroenteritis": "Acute Diarrhoeal Disease",
    "acute xxi. diarrheal disease": "Acute Diarrhoeal Disease",
    "chandipura": "Chandipura Virus",
    "chickenpo": "Chickenpox",
    "chickungunya": "Chikungunya",
    "dengue & chickunguny a": "Dengue/Chikungunya",
    "dengue & chickungunya": "Dengue/Chikungunya",
    "dengue fever": "Dengue",
    "diphtheri a": "Diphtheria",
    "fever (mixed infection)": "Fever",
    "fever (viral encephalitis)": "Acute Encephalitis Syndrome",
    "fever with altered sensorium": "Acute Encephalitis Syndrome",
    "h1n1 (confirmed)": "H1N1",
    "influenza a": "H1N1",
    "japanese": "Japanese Encephalitis",
    "leptospirosi s": "Leptospirosis",
    "seasonal influenza a (h1n1)": "H1N1",
    "seasonal influenza a(h1n1": "H1N1",
    "seasonal influenza a(h1n1)": "H1N1",
    "fever with joint pain": "Chikungunya",
    "influenza (h1n1)": "H1N1",
    "mealses": "Measles",
    "upper respiratory tract infection": "Acute Respiratory Infection",
    "viral hepatitis a&e": "Viral Hepatitis",
    "aes-je": "Acute Encephalitis Syndrome (JE)",
    "acute diarrheal": "Acute Diarrhoeal Disease",
    "acute diarrheal disorder": "Acute Diarrhoeal Disease",
    "acute encephalitis syndrome (aes)": "Acute Encephalitis Syndrome",
    "acute gastroenter itis": "Acute Diarrhoeal Disease",
    "acute jatropha curcas (ratanjot) food poisoning": "Food Poisoning",
    "acute viral conjunctivitis": "Viral Conjunctivitis",
    "acutediarrh eal disease": "Acute Diarrhoeal Disease",
    "acutediarrheal disease": "Acute Diarrhoeal Disease",
    "chpv": "Chandipura Virus",
    "chandipura viral disease": "Chandipura Virus",
    "cholera (classical)": "Cholera",
    "cutaneous anthrax (provisional)": "Cutaneous Anthrax",
    "dengue & chikunguny a": "Dengue/Chikungunya",
    "dengue and chikunguny a": "Dengue/Chikungunya",
    "dengue, and scrub typhus": "Dengue/Rickettsial Scrub Typhus",
    "diptheria": "Diphtheria",
    "epidemic typhus": "Typhus Fever",
    "falciparum malaria": "Malaria",
    "fever (malaria + dengue)": "Dengue/Malaria",
    "fever/malaria": "Malaria",
    "food (seed) poisoning": "Food Poisoning",
    "food borne illness": "Food Poisoning",
    "food poisoning (bamangadh)": "Food Poisoning",
    "food poisoning (provisional)": "Food Poisoning",
    "gastroenter itis": "Acute Diarrhoeal Disease",
    "gastroenteritis": "Acute Diarrhoeal Disease",
    "h3n2": "H3N2",
    "hsv encephalitis": "Acute Encephalitis Syndrome",
    "hepatitis -e": "Viral Hepatitis-E",
    "hepatitis a&e": "Viral Hepatitis",
    "hepatitis-c": "Viral Hepatitis-C",
    "hepatitis-e": "Viral Hepatitis-E",
    "influenza (ari)": "Acute Respiratory Infection",
    "influenza like illness": "Acute Respiratory Infection",
    "je": "Japanese Encephalitis",
    "leptospirosis and hepatitis a": "Leptospirosis",
    "malaria ( plasmodium falciparum)": "Malaria",
    "malaria (p. falciparum)": "Malaria",
    "malaria falciparum": "Malaria",
    "malaria pf": "Malaria",
    "malaria vivax": "Malaria",
    "measles suspected": "Measles",
    "measles and chickenpox": "Measles/Chickenpox",
    "measles& rubella": "Measles & Rubella",
    "mushroom (amanita phalloides) poisoning": "Food Poisoning",
    "paederus dermatitis from rove beetle": "Paederus Dermatitis",
    "poisoning": "Food Poisoning",
    "primary amoebic meningo encephalitis (pam)": "Primary Amoebic Meningo Encephalitis",
    "scrub typhus and chikungunya": "Rickettsial Scrub Typhus/Chikungunya",
    "scrub typhus and dengue": "Rickettsial Scrub Typhus/Dengue",
    "shigellosis": "Dysentery",
    "staphylococcal food poisoning": "Food Poisoning",
    "suspected chickenpox": "Chickenpox",
    "suspected cutaneous anthrax": "Cutaneous Anthrax",
    "suspected dengue": "Dengue",
    "suspected diphtheria": "Diphtheria",
    "suspected enteric fever": "Enteric Fever",
    "suspected hepatitis": "Viral Hepatitis",
    "suspected mumps": "Mumps",
    "suspected mushroom poisoning": "Food Poisoning",
    "suspected pertussis": "Pertussis",
    "suspected rubella": "Rubella",
    "suspected typhoid fever": "Enteric Fever",
    "suspected viral hepatitis": "Viral Hepatitis",
    "suspected dengue": "Dengue",
    "suspecteddi phtheria": "Diphtheria",
    "typhus fever": "Typhus Fever",
    "viralhepatitis e": "Viral Hepatitis-E",
    "visceral leishmaniasis": "Kala-Azar",
    "aes/japanese encephalitis": "Acute Encephalitis Syndrome (JE)",
    "chickenpox & mumps": "Chickenpox/Mumps",
    "fever & headache": "Fever",
    "fever with arthralgia": "Fever",
    "fever with cough": "Fever",
    "food poisoning (eiec and shigella)": "Food Poisoning",
    "herpes simplex encephalitis": "Acute Encephalitis Syndrome",
    "kyasanur": "Kyasanur Forest Disease",
    "leptospirosis, dengue& scrub typhus": "Leptospirosis/Dengue/Rickettsial Scrub Typhus",
    "malaria (pf)": "Malaria",
    "measles and chicken pox": "Measles/Chickenpox",
    "shigella": "Dysentery",
    "suspected chikungunya": "Chikungunya",
    "suspected dengue & chikungunya": "Dengue/Chikungunya",
    "suspected typhoid": "Enteric Fever",
    "typhoid + scrub typhus + dengue": "Enteric Fever/Rickettsial Scrub Typhus/Dengue",
    "vivax malaria": "Malaria",
    "zika virus disease (zvd)": "Zika Virus Disease",
    "chickenpox suspected": "Chickenpox",
    "chikunguniya": "Chikungunya",
    "chikunugya": "Chikungunya",
    "dvd": "Viral Fever", # Or Zika Virus Disease? No, DVD is sometimes Dengue Viral Disease... I'll map it to Dengue
    "dengue & je": "Dengue/Japanese Encephalitis",
    "fever with body pain": "Fever",
    "indigenous malaria": "Malaria",
    "influenza a h3n2": "H3N2",
    "influenza-b": "Influenza B",
    "leptospirosis and chikungunya": "Leptospirosis/Chikungunya",
    "malaria fever": "Malaria",
    "measles?": "Measles",
    "meliodosis": "Melioidosis",
    "neonatal tetanus": "Neonatal Tetanus",
    "neonatal tetanus?": "Neonatal Tetanus",
    "nipah virus": "Nipah Virus",
    "provisional chickenpox": "Chickenpox",
    "provisional chickenpox under surveillance": "Chickenpox",
    "seasonal influenza": "Acute Respiratory Infection",
    "trichenellosis": "Trichinellosis",
    "vomiting and diarrhea": "Acute Diarrhoeal Disease",
    "zika virus": "Zika Virus Disease",
    "dvd": "Dengue",
    "acute diarrheal disease (rota virus)": "Acute Diarrhoeal Disease",
    "acute diarrheal disease (shigella)": "Acute Diarrhoeal Disease",
    "acute diarrheal disease (shigellosis)": "Acute Diarrhoeal Disease",
    "acute diarrhoea disease": "Acute Diarrhoeal Disease",
    "acute viral fever": "Viral Fever",
    "chandipura (viral encephalitis)": "Chandipura Virus",
    "chandipura viral encephalitis": "Chandipura Virus",
    "chikungunya & leptospirosis": "Leptospirosis/Chikungunya",
    "chikungunya /dengue": "Dengue/Chikungunya",
    "crimean congo haemorrhagic fever (cchf)": "Crimean-Congo Hemorrhagic Fever",
    "dengue & leptospirosis": "Dengue/Leptospirosis",
    "food poising": "Food Poisoning",
    "food poisoning (caster fruit)": "Food Poisoning",
    "food poisoning (salmonellosi s)": "Food Poisoning",
    "food poisoning vomiting": "Food Poisoning",
    "hepatitis (e & a)": "Viral Hepatitis",
    "hepatits a": "Viral Hepatitis-A",
    "influenza -b": "Influenza B",
    "leishmaniosis": "Kala-Azar",
    "leptospirosis & scrub typhus": "Leptospirosis/Rickettsial Scrub Typhus",
    "mixed fever": "Fever",
    "nipah": "Nipah Virus",
    "provisional measles": "Measles",
    "salmonellosis": "Enteric Fever",
    "suspected cholera": "Cholera",
    "suspected hepatitis a": "Viral Hepatitis-A",
    "suspected jaundice": "Jaundice",
    "suspected meningitis": "Acute Encephalitis Syndrome",
    "suspected scrub typhus": "Rickettsial Scrub Typhus",
    "trypanosomia sis": "Trypanosomiasis",
    "typhoid & chikungunya": "Enteric Fever/Chikungunya",
    "viral hepatitis a & e/ leptospirosis": "Viral Hepatitis/Leptospirosis",
    "viral hepatits a & e": "Viral Hepatitis",
    "diarrheal": "Acute Diarrhoeal Disease",
    "covid-19": "COVID-19",
    "covid19": "COVID-19",
    "covid 19": "COVID-19",
    "crimean": "Crimean-Congo Hemorrhagic Fever",
    "congo": "Crimean-Congo Hemorrhagic Fever",
    "haemorrhagic": "Crimean-Congo Hemorrhagic Fever",
    "crimean congo haemorrhagi c fever": "Crimean-Congo Hemorrhagic Fever",
    "respiratory": "Acute Respiratory Infection",
    "infection": "Acute Respiratory Infection",
    "kyassanur forest disease": "Kyasanur Forest Disease",
    "hepatitis a (suspected)": "Viral Hepatitis-A",
    "bhc poisoning": "BHC Poisoning",
    "jatropha poisoning": "Jatropha Poisoning",
    "shigella sonnei": "Dysentery",
    "suspected epidemic dropsy": "Epidemic Dropsy",
    "suspected poisoning": "Food Poisoning",
    "leptospirosis and scrub typhus": "Leptospirosis/Rickettsial Scrub Typhus",
    "acute diarrhoeal diarrhoea": "Acute Diarrhoeal Disease",
    "convulsions of unknown cause": "Convulsions of Unknown Cause",
    "dengue chikungunya": "Dengue/Chikungunya",
    "dog bite": "Dog Bite",
    "dog Bite": "Dog Bite",
    "enteric fever (typhoid)": "Enteric Fever",
    "fever with rashes": "Measles",
    "fever/dengue": "Dengue",
    "gastroenterit is": "Acute Diarrhoeal Disease",
    "hand foot and mouth disease (hfmd)": "Hand, Foot and Mouth Disease",
    "malaria/ dengue": "Dengue/Malaria",
    "measles rubella": "Measles & Rubella",
    "measles rubella (provisional)": "Measles & Rubella",
    "mumps (provisional)": "Mumps",
    "provisional food poisoning": "Food Poisoning",
    "rabies": "Rabies",
    "scrub": "Rickettsial Scrub Typhus",
    "scrub typhus dengue leptospirosis": "Rickettsial Scrub Typhus/Dengue/Leptospirosis",
    "suspected japanese encephalitis": "Japanese Encephalitis",
    "typhoid (enteric fever)": "Enteric Fever",
    "visceral leishmaniosis": "Kala-Azar",
    "zika": "Zika Virus Disease",
    "dengue/rickettsial scrub typhus": "Dengue/Rickettsial Scrub Typhus",
    "acute diarrheal disease (norovirus)": "Acute Diarrhoeal Disease (Norovirus)",
    "acute gastro- enteritis": "Acute Diarrhoeal Disease",
    "acute gastro-enteritis": "Acute Diarrhoeal Disease",
    "acute meningoence phalitis (naegleria fowleri)": "Acute Meningoencephalitis (Naegleria fowleri)",
    "allergic conjunctivitis": "Allergic Conjunctivitis",
    "chemical gas poisoning": "Chemical Gas Poisoning",
    "cutaneous leishmaniasis": "Cutaneous Leishmaniasis",
    "cutaneous leishmaniosis": "Cutaneous Leishmaniasis",
    "dengue & scrub typhus": "Dengue/Rickettsial Scrub Typhus",
    "dengue & scrub typhus": "Dengue/Rickettsial Scrub Typhus",
    "fever & urti": "Fever",
    "fever with rash (enterovirus)": "Fever With Rash (Enterovirus)",
    "food poisoning (noro virus)": "Food Poisoning (Norovirus)",
    "human rabies": "Rabies",
    "influenza (h3n2)": "H3N2",
    "influenza a (h3n2)": "H3N2",
    "lymes disease": "Lyme Disease",
    "malaria (pv)": "Malaria",
    "malaria and dengue": "Dengue/Malaria",
    "monkey pox": "Monkeypox",
    "monkeypox": "Monkeypox",
    "noro virus": "Norovirus",
    "norovirus": "Norovirus",
    "pyrexia of unknown origin": "Fever of Unknown Origin (PUO)",
    "suspected acute viral hepatitis": "Viral Hepatitis",
    "suspected filariasis": "Filariasis",
    "suspected swine flu (h1n1)": "H1N1",
    "acute flaccid paralysis (epstein bar virus & human herpes virus 7)": "Acute Flaccid Paralysis",
    "acute diarrheal disease (klebsiella)": "Acute Diarrhoeal Disease (Klebsiella)",
    "acute gastritis": "Acute Gastritis",
    "acute gastroenteri tis": "Acute Diarrhoeal Disease",
    "acute gastroenteriti s": "Acute Diarrhoeal Disease",
    "adeno virus": "Adenovirus",
    "adenovirus": "Adenovirus",
    "animal bite - dog bite": "Dog Bite",
    "animal bite dog bite": "Dog Bite",
    "animal bite- snake bite": "Snake Bite",
    "chickenpox & measles": "Chickenpox/Measles",
    "chikenpox": "Chickenpox",
    "cutaneous leishmaniasis (kala-azar)": "Kala-Azar",
    "dysentery (shigella)": "Dysentery",
    "fever of unknown cause": "Fever of Unknown Origin (PUO)",
    "fever of unknown origin": "Fever of Unknown Origin (PUO)",
    "fever of unknown origin": "Fever of Unknown Origin (PUO)",
    "food poisoning (shigella sonnie)": "Food Poisoning (Shigella)",
    "hand foot mouth diseases.": "Hand, Foot and Mouth Disease",
    "hepatitis a and e": "Viral Hepatitis",
    "influenza h3n2": "H3N2",
    "leptospirosis & dengue": "Leptospirosis/Dengue",
    "others": "Others",
    "probable leishmaniasis": "Kala-Azar",
    "suspected dengue fever": "Dengue",
    "suspected human rabies": "Rabies",
    "suspected rabies death": "Rabies",
    "tetanus": "Tetanus",
    "nipah virus": "Nipah Virus",
    "snake bite": "Snake Bite",
    "ari- influenza like illness(ili)": "Acute Respiratory Infection",
    "acute encephalitic syndrome (chandipura virus)": "Acute Encephalitis Syndrome (Chandipura Virus)",
    "acute gastroenterit is": "Acute Diarrhoeal Disease",
    "acute gastroenteriti": "Acute Diarrhoeal Disease",
    "acute hepatitis a": "Viral Hepatitis-A",
    "acute hepatitis b": "Viral Hepatitis-B",
    "acute hepatitis-a": "Viral Hepatitis-A",
    "amoebic encephalitis": "Amoebic Encephalitis",
    "food poisoning (mushroom poisoning)": "Food Poisoning",
    "hand foot mouth disease (hfmd)": "Hand, Foot and Mouth Disease",
    "influenza": "Influenza",
    "mpox": "Monkeypox",
    "only fever < 7 days": "Fever",
    "paratyphoid": "Enteric Fever",
    "poliomyelitis (vaccine- derived polio virus)": "Acute Flaccid Paralysis",
    "primary amoebic meningo- encephalitis": "Primary Amoebic Meningo Encephalitis",
    "suspected acute hepatitis": "Viral Hepatitis",
    "rickettsial scrub typhus/leptospirosis": "Rickettsial Scrub Typhus/Leptospirosis",
    "scrub typhus and leptospirosis": "Rickettsial Scrub Typhus/Leptospirosis",
    "enteric fever/viral hepatitis-e": "Enteric Fever/Viral Hepatitis-E",
    "typhoid & hepatitis e": "Enteric Fever/Viral Hepatitis-E",
    "chikecke npox": "Chickenpox",
    "acute gastroente ritis": "Acute Diarrhoeal Disease",
    "acute gastroenterit is (norovirus)": "Acute Diarrhoeal Disease (Norovirus)",
    "acute encephalitis syndrome (suspected chpv)": "Acute Encephalitis Syndrome (Chandipura Virus)",
    "complicate d malaria (plasmodiu m falciparum)": "Malaria",
    "crimean- congo haemorrhagi c fever": "Crimean-Congo Hemorrhagic Fever",
    "dengue & malaria (p.vivax)": "Dengue/Malaria",
    "suspecte d food poisoning": "Food Poisoning",
    "suspected food poisoning (klebsiella)": "Food Poisoning",
    "suspected food poisoning (mushroo m poisoning)": "Food Poisoning",
    "suspected food poisoning (salmonella)": "Food Poisoning",
    "suspected hfmd": "Hand, Foot and Mouth Disease",
    "un differentiate d fever": "Fever",
}

def normalize_disease(disease):
    return DISEASE_NORMALIZE.get(disease.lower(), disease)


# ── main extraction ─────────────────────────────────────────────────

def extract_pdf(pdf_path):
    records = []

    with pdfplumber.open(pdf_path) as pdf:
        week_num, year = extract_week_info(pdf)
        carry_state = ""

        for pg_idx, page in enumerate(pdf.pages):
            tables = page.extract_tables({
                "vertical_strategy": "lines",
                "horizontal_strategy": "lines",
            })
            if not tables:
                continue

            for table in tables:
                n_cols = len(table[0]) if table else 0
                if n_cols <= 5 or len(table) < 2:
                    continue

                layout = pick_layout(table)
                if layout is None:
                    continue

                for row in table:
                    while len(row) < n_cols + 5:
                        row.append(None)

                    if is_header_or_skip(row, n_cols):
                        continue

                    raw_state = get_cell(row, layout["state"])
                    raw_district = get_cell(row, layout["district"])
                    raw_disease = get_cell(row, layout["disease"])
                    
                    # If disease is empty or generic string, scan adjacent columns (merged cell issue)
                    if not raw_disease or raw_disease.lower() in ("disease", "illness", "no", "disease/ illness", "disease/illness"):
                        ci = layout["disease"]
                        for offset in (1, -1, 2, -2):
                            alt = get_cell(row, ci + offset)
                            if alt and len(alt) > 2 and re.search(r'[a-zA-Z]', alt):
                                # Make sure it's not cases format or date format
                                if not re.match(r'^\d+\s*/\s*\d+$', alt) and not re.match(r'^\d{2}[./]\d{2}[./]\d{2,4}$', alt):
                                    if alt.lower() not in ("disease/ illness", "disease/illness", "illness", "disease", "no", "name of state/ut", "state/ut"):
                                        clean_alt = strip_roman_prefix(alt).lower().rstrip(",").strip()
                                        clean_alt = DISEASE_NORMALIZE.get(clean_alt, clean_alt).lower()
                                        if clean_alt in KNOWN_DISEASES or (len(clean_alt) >= 4 and any(clean_alt in kd for kd in KNOWN_DISEASES)):
                                            raw_disease = alt
                                            break
                                        
                    raw_cases = get_cell(row, layout.get("cases", -1))
                    raw_deaths = get_cell(row, layout.get("deaths", -1))
                    # If cases is empty, scan adjacent columns
                    if not raw_cases or not raw_cases.strip().isdigit():
                        ci = layout.get("cases", 5)
                        for offset in (-1, 1, -2, 2, -3, 3):
                            alt = get_cell(row, ci + offset)
                            if alt and (re.match(r'^\d+\s*/\s*\d+$', alt) or alt.isdigit()):
                                raw_cases = alt
                                break
                    
                    raw_start = get_cell(row, layout.get("start_date", -1))
                    # If start empty, scan neighbors
                    if not raw_start and layout.get("start_date", -1) >= 0:
                        ci = layout["start_date"]
                        for offset in (-1, 1, -2, 2):
                            alt = get_cell(row, ci + offset)
                            if alt and re.match(r'^\d{2}[./]\d{2}[./]\d{2,4}$', alt):
                                raw_start = alt
                                break
                                
                    raw_report = get_cell(row, layout.get("report_date", -1)) if layout.get("report_date", -1) >= 0 else ""
                    if not raw_report and layout.get("report_date", -1) >= 0:
                        ci = layout["report_date"]
                        for offset in (-1, 1, -2, 2):
                            alt = get_cell(row, ci + offset)
                            if alt and re.match(r'^\d{2}[./]\d{2}[./]\d{2,4}$', alt):
                                raw_report = alt
                                break
                                
                    raw_status = get_cell(row, layout.get("status", -1)) if layout.get("status", -1) >= 0 else ""
                    if not raw_status and layout.get("status", -1) >= 0:
                        ci = layout["status"]
                        for offset in (-1, 1, -2, 2):
                            alt = get_cell(row, ci + offset)
                            if alt and alt.lower() in ("under control", "under surveillance"):
                                raw_status = alt
                                break
                                
                    raw_comments = get_cell(row, layout["comments"])
                    if not raw_comments or len(raw_comments) < 5:
                        ci = layout["comments"]
                        # scan left manually since comments are often shifted left due to split cases/deaths
                        for offset in (-1, -2, -3, 1, 2):
                            alt = get_cell(row, ci + offset)
                            if alt and len(alt) > 15: # comments are usually long strings
                                raw_comments = alt
                                break

                    if not raw_disease and not raw_cases and not raw_district:
                        continue

                    # 2025 Fix: If State is actually a Unique ID, it means the entire row is shifted left by 1
                    if is_2025_unique_id(raw_state):
                        # Shift: ID at index N, State at index N+1, District at index N+2...
                        # We re-extract based on layout + 1 offset
                        raw_state = get_cell(row, layout["state"] + 1)
                        raw_district = get_cell(row, layout["district"] + 1)
                        raw_disease = get_cell(row, layout["disease"] + 1)
                        raw_cases = get_cell(row, layout.get("cases", 5) + 1)
                        raw_deaths = get_cell(row, layout.get("deaths", 6) + 1)
                        raw_start = get_cell(row, layout.get("start_date", 7) + 1)
                        # Avoid shifting too far for report_date if it was already -1
                        rep_idx = layout.get("report_date", -1)
                        raw_report = get_cell(row, rep_idx + 1) if rep_idx >= 0 else ""
                        raw_status = get_cell(row, layout.get("status", 9) + 1)
                        raw_comments = get_cell(row, layout.get("comments", 10) + 1)

                    if raw_disease.lower() in ("disease/ illness", "disease/illness",
                                                "illness", "disease", "no", "x", 
                                                "name of state/ut", "disease/",
                                                "name of", "name of district"):
                        continue

                    if len(raw_disease) > 150:
                        continue

                    if re.match(r"^\d+\.?$", raw_disease.strip()):
                        continue

                    if raw_disease.strip() in ("&", ",", ".", "-", "/", "???"):
                        continue

                    # Skip district lists leaking into disease column (e.g. "Ahmednagar, Aurangabad, Mumbai...")
                    if "," in raw_disease and len(raw_disease) > 20:
                        continue
                    # Skip known district-pair strings that leaked into disease
                    if raw_disease.lower() in ("jammu and kishtwar",):
                        continue

                    # Clean state
                    raw_state = raw_state.rstrip("*").strip(". ").strip()
                    # Strip (IHIP) suffix from 2025+ states
                    raw_state = re.sub(r'\s*\(IHIP\)\s*$', '', raw_state, flags=re.IGNORECASE).strip()
                    if raw_state.lower() in ("name of", "name of state/ut", ""):
                        continue
                    s_lower = raw_state.lower()
                    
                    if s_lower in ("maharasht ra", "maharash tra", "maahrashtra", "maharastra", "maharashtra maharashtra", "maharashtr a", "maharasthra", "maharas htra"):
                        raw_state = "Maharashtra"
                    elif "madhya" in s_lower:
                        raw_state = "Madhya Pradesh"
                    elif "tamil" in s_lower or s_lower in ("tami nadu", "tamilnadu"):
                        raw_state = "Tamil Nadu"
                    elif "jammu" in s_lower or "kashmir" in s_lower or s_lower == "j&k":
                        raw_state = "Jammu & Kashmir"
                    elif s_lower in ("chhatisgarh", "chhatttisgarh", "chhattisgarh chhattisgarh", "chattigarh", "chattisgarh", "chhattisgarh", "chhattisgar h", "chhattis garh", "chhattisga rh"):
                        raw_state = "Chhattisgarh"
                    elif s_lower in ("himachal . pradesh", "himachal", "himanchal pradesh"):
                        raw_state = "Himachal Pradesh"
                    elif "rajasthan" in s_lower or s_lower == "rajastha n":
                        raw_state = "Rajasthan"
                    elif "bengal" in s_lower:
                        raw_state = "West Bengal"
                    elif "uttar pradesh" in s_lower or s_lower == "uttar pradesh uttar pradesh" or "u.p." in s_lower or s_lower == "uttar":
                        raw_state = "Uttar Pradesh"
                    elif "andhra" in s_lower:
                        raw_state = "Andhra Pradesh"
                    elif s_lower in ("pradesh",):
                        raw_state = ""
                    elif "andaman" in s_lower or "nicobar" in s_lower:
                        raw_state = "Andaman and Nicobar Islands"
                    elif "dadra" in s_lower or "d&n haveli" in s_lower or "d & n haveli" in s_lower or "dadar" in s_lower:
                        raw_state = "Dadra and Nagar Haveli"
                    elif "daman" in s_lower or "dama and diu" in s_lower or "diu" in s_lower:
                        raw_state = "Daman & Diu"
                    elif "gujrat" in s_lower or "gujarat" in s_lower:
                        raw_state = "Gujarat"
                    elif "karnatak" in s_lower and "karnataka" not in s_lower:
                        raw_state = "Karnataka"
                    elif s_lower in ("karnata ka",):
                        raw_state = "Karnataka"
                    elif s_lower == "karnataka karnataka" or "p-ncdc karnataka" in s_lower:
                        raw_state = "Karnataka"
                    elif "kerala" in s_lower or "kerela" in s_lower:
                        raw_state = "Kerala"
                    elif "lakshwdeep" in s_lower or "lakshadweep" in s_lower:
                        raw_state = "Lakshadweep"
                    elif "odisha" in s_lower or "odhisha" in s_lower or "orissa" in s_lower:
                        raw_state = "Odisha"
                    elif "arunchal" in s_lower or "arunachal" in s_lower or "aruncahal" in s_lower:
                        raw_state = "Arunachal Pradesh"
                    elif "uttarakhand" in s_lower or "uttarakhan d" in s_lower or "uttaranchal" in s_lower or "uttarkhand" in s_lower or "uttrakhand" in s_lower or s_lower == "uttarkhan d":
                        raw_state = "Uttarakhand"
                    elif "chandigarh" in s_lower or "chandigar h" in s_lower:
                        raw_state = "Chandigarh"
                    elif "haryana" in s_lower or "harayana" in s_lower:
                        raw_state = "Haryana"
                    elif "jharkhand" in s_lower or s_lower in ("jharkha nd", "jharkhan d"):
                        raw_state = "Jharkhand"
                    elif "telengana" in s_lower or "telangana" in s_lower or "telangpana" in s_lower or s_lower == "telanga na":
                        raw_state = "Telangana"
                    elif "puducherry" in s_lower or "puduchchery" in s_lower or "pondicherry" in s_lower:
                        raw_state = "Puducherry"
                    elif "meghalay" in s_lower:
                        raw_state = "Meghalaya"
                        
                    # State extraction caught a disease or district
                    if normalize_disease(raw_state).lower() in KNOWN_DISEASES:
                        continue
                    if raw_state.lower() in KNOWN_DISTRICTS:
                        continue

                    # State carry-forward
                    if raw_state:
                        carry_state = raw_state
                    state = carry_state

                    district = raw_district.strip()
                    disease = strip_roman_prefix(raw_disease)
                    disease = normalize_disease(disease)
                    
                    # 2025 Fix: If disease name is actually a district name (common repeat-column issue), shift index
                    # Check against the district field or the KNOWN_DISTRICTS set
                    if disease.lower() in KNOWN_DISTRICTS or (district and disease.lower() == district.lower()):
                        # Try picking from the NEXT index for disease and cases
                        cand_disease = get_cell(row, layout["disease"] + (1 if not is_2025_unique_id(get_cell(row, layout["state"])) else 2))
                        # Wait, the relative shift is easier to handle if we know if the first shift already happened
                        shift = 1 if is_2025_unique_id(get_cell(row, layout["state"])) else 0
                        
                        # Simpler: if we think we found a district-type leak, try layout["disease"] + shift + 1
                        new_disease_idx = layout["disease"] + shift + 1
                        new_disease_raw = get_cell(row, new_disease_idx)
                        if new_disease_raw and normalize_disease(new_disease_raw).lower() in KNOWN_DISEASES:
                            # Confirmed leak. Fix the remaining fields for this row.
                            disease = normalize_disease(new_disease_raw)
                            raw_cases = get_cell(row, new_disease_idx + 1)
                            raw_deaths = get_cell(row, new_disease_idx + 2)
                            raw_start = get_cell(row, new_disease_idx + 3)
                            # etc. (Mainly cases/deaths/start are most important)
                        elif new_disease_raw and len(new_disease_raw) > 3:
                            # Heuristic: if it looks like a disease name, use it
                             disease = normalize_disease(new_disease_raw)

                    cases, deaths = split_cases_deaths(raw_cases)
                    if not deaths and raw_deaths:
                        d_clean = raw_deaths.strip().replace('*', '')
                        m = re.search(r'^\s*(\d+)', d_clean)
                        if m:
                            deaths = m.group(1)
                        elif d_clean.isdigit():
                            deaths = d_clean
                    comments = raw_comments
                    
                    # Clean cases of text (e.g. '652 (lab confirmed cases)')
                    if cases and not cases.isdigit():
                        c_match = re.search(r'^\s*(\d+)', cases)
                        if c_match:
                            cases = c_match.group(1)
                            
                    # Fallback for missing cases: extract from comments
                    if not cases and comments:
                        c_match = re.search(r'(?i)(\d+)\s+cases', comments)
                        if c_match:
                            cases = c_match.group(1)
                            
                    start_date = parse_date(raw_start)
                    report_date = parse_date(raw_report)
                    status = clean(raw_status)

                    # Fallback for missing district: extract from comments
                    if not district and comments:
                        # Looking for "District X", "Dist. X", "Distrcit", "Disrict", etc.
                        dist_match = re.search(r'(?i)(?:district|distrcit|disrict|distt\.|dist\.)\s+([A-Za-z\-\s]+?)(?:[.,;]|\s+due\s+to|\s+in\s+|\s+by\s+|\n|$)', comments)
                        if dist_match:
                            # Clean the captured group
                            d_cand = dist_match.group(1).strip()
                            # Common trailing stop words
                            d_cand = re.sub(r'(?i)\s+(due|investigated|the|in|by|which|with|and|from|reported).*', '', d_cand).strip()
                            if len(d_cand) > 2 and len(d_cand) < 30:
                                district = d_cand
                        elif "jammu" in state.lower() or "kashmir" in state.lower():
                            block_match = re.search(r'(?i)block\s+([A-Za-z\-\s]+?)(?:[.,;]|\s+due\s+to|\s+in\s+|\s+by\s+|\n|$)', comments)
                            if block_match:
                                b_cand = block_match.group(1).strip()
                                b_cand = re.sub(r'(?i)\s+(due|investigated|the|in|by|which|with|and|from|reported).*', '', b_cand).strip()
                                if len(b_cand) > 2 and len(b_cand) < 30:
                                    district = b_cand
                                
                    # Fallback for missing disease: infer from comments
                    if not disease and comments:
                        c_lower = comments.lower()
                        if "diarrhoea" in c_lower or "loose motion" in c_lower:
                            disease = "Acute Diarrhoeal Disease"
                        elif "jaundice" in c_lower:
                            disease = "Viral Hepatitis"
                        elif "fever with rash" in c_lower and "maculopapular" in c_lower:
                            disease = "Measles"
                        elif "vesicular rash" in c_lower:
                            disease = "Chickenpox"
                        elif "joint pain" in c_lower:
                            disease = "Chikungunya"
                        elif "fever" in c_lower:
                            disease = "Fever"
                            
                    if not district and not disease:
                        continue

                    # Skip bogus district values
                    if district.lower() in ("of", "district", "name", "state", "sr.",
                                            "state/ut", "name of state/ut", "report"):
                        continue
                    
                    # summary rows
                    if "submitted" in district.lower() or "states/ut" in district.lower():
                        continue
                    
                    # Garbage data filters
                    if "ssttaatteess" in district.lower() or "ssttaatteess" in state.lower() or "ssttaatteess" in disease.lower():
                        continue
                    if "dddiiissseeeaaassseee" in district.lower() or "dddiiissseeeaaassseee" in state.lower() or "dddiiissseeeaaassseee" in disease.lower():
                        continue
                    if "week" in disease.lower() or "suspected" == disease.lower().strip() or "29 (confir med cases)" == disease.lower():
                        continue

                    if state.lower() in ("state/ut", "name of state/ut", "state"):
                        continue

                    # Skip rows with no data at all
                    if not cases and not deaths and not start_date and not report_date:
                        if not disease or not district:
                            continue

                    # Skip unknown diseases with no cases
                    disease_lower = disease.lower().rstrip(",").strip()
                    if "states/ut" in disease_lower or "reporting status" in disease_lower or "nil" in disease_lower:
                        continue
                        
                    if disease_lower not in KNOWN_DISEASES:
                        if not cases and not deaths:
                            continue

                    # Skip district-name-as-disease
                    if disease_lower in KNOWN_DISTRICTS:
                        continue

                    disease = disease.rstrip(",").strip()

                    records.append({
                        "year": year,
                        "week": week_num,
                        "state": state,
                        "district": district,
                        "disease": disease,
                        "cases": cases,
                        "deaths": deaths,
                        "start_date": start_date,
                        "report_date": report_date,
                        "status": status,
                        "comments": comments,
                    })

    return records


def main():
    all_records = []
    pdf_files = sorted(set(f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")))
    # Skip duplicate files by prioritizing "real" names
    seen_weeks = set()
    unique_files = []
    # Sort: put filenames with "wk" or "week" or "Final" first
    pdf_files.sort(key=lambda x: (
        0 if any(k in x.lower() for k in ["wk", "week", "final"]) else 1,
        x.lower()
    ))

    for fname in pdf_files:
        # Regex to find week like "10th wk" or "4th Week"
        week_match = re.search(r"(\d+)(?:st|nd|rd|th)?\s*(?:wk|week)", fname, re.IGNORECASE)
        if week_match:
            week = week_match.group(1)
            if week not in seen_weeks:
                seen_weeks.add(week)
                unique_files.append(fname)
        else:
            # For obscurely named files, keep them (might be extra weeks)
            unique_files.append(fname)

    print(f"Processing {len(unique_files)} unique PDFs from {PDF_DIR}")

    for fname in unique_files:
        pdf_path = os.path.join(PDF_DIR, fname)
        try:
            records = extract_pdf(pdf_path)
            print(f"  {fname}: {len(records)} records")
            all_records.extend(records)
        except Exception as e:
            print(f"  {fname}: ERROR - {e}")
            import traceback
            traceback.print_exc()

    # Normalize disease names
    for r in all_records:
        r["disease"] = normalize_disease(r["disease"])

    # Write CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(all_records)

    print(f"\nTotal records: {len(all_records)}")
    print(f"Output: {OUTPUT_CSV}")

    # Diagnostic summary
    states = sorted(set(r["state"] for r in all_records if r["state"]))
    diseases = sorted(set(r["disease"] for r in all_records if r["disease"]))
    print(f"Unique states ({len(states)}): {states}")
    print(f"Unique diseases ({len(diseases)}): {diseases}")

    bad_states = [s for s in states if not is_known_state(s)]
    if bad_states:
        print(f"\nWARNING - Unrecognized states ({len(bad_states)}): {bad_states}")
    else:
        print(f"\nAll {len(states)} states are valid!")

    suspicious = [d for d in diseases if d.lower() not in KNOWN_DISEASES]
    if suspicious:
        print(f"\nSuspicious diseases ({len(suspicious)}): {suspicious}")
    else:
        print(f"\nAll {len(diseases)} diseases are recognized!")

    # Date validation
    bad_dates = []
    for i, r in enumerate(all_records):
        for col in ("start_date", "report_date"):
            v = r[col]
            if v and not DATE_PATTERN.match(v):
                bad_dates.append(f"Row {i}: {col}={v[:60]!r}")
    if bad_dates:
        print(f"\nWARNING - Bad dates ({len(bad_dates)}):")
        for b in bad_dates[:10]:
            print(f"  {b}")
    else:
        print(f"\nAll dates are valid!")

    # Show weeks
    weeks = sorted(set(int(r["week"]) for r in all_records if r["week"]))
    years = sorted(set(r["year"] for r in all_records if r["year"]))
    print(f"\nYears: {years}")
    print(f"Weeks ({len(weeks)}): {weeks}")

    # Sample
    print("\n=== Sample rows ===")
    for r in all_records[:3]:
        print(r)

    # Empty cases
    empty_cases = [r for r in all_records if not r["cases"]]
    if empty_cases:
        print(f"\n=== Rows with empty cases ({len(empty_cases)}) ===")
        for r in empty_cases[:5]:
            print(r)


if __name__ == "__main__":
    main()
