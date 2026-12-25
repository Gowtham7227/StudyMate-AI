import asyncio
import json
import re
from typing import Optional
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from backend.app.db.session import async_session_maker
from backend.app.db.models import CurriculumSource, Subject, Topic, TopicAlias, TopicStreamMapping

def normalize_alias_text(text: str) -> str:
    """Normalize alias text: lowercase, strip punctuation variations, single spacing."""
    cleaned = re.sub(r"[\s\-_:,]+", " ", text.strip().lower())
    return cleaned

VERIFIED_SOURCES = [
    {
        "id": "src_ncert_school_2024",
        "board_or_state": "NCERT / CBSE",
        "academic_year": "2024-2025",
        "textbook_title": "NCERT Rationalised Science & Mathematics (Classes 1-10)",
        "textbook_edition": "Rationalised Edition 2023-24",
        "publication_source": "NCERT Publication Division, New Delhi",
        "document_ref": "ISBN 978-81-7450-492-0",
    },
    {
        "id": "src_scert_ap_2026",
        "board_or_state": "Andhra Pradesh SCERT / Department of School Education",
        "academic_year": "2026-2027",
        "textbook_title": "AP SCERT Bilingual School Textbooks & Syllabus (Classes 1-10)",
        "textbook_edition": "2026-2027 Official Portal Catalogue",
        "publication_source": "State Council of Educational Research and Training, Andhra Pradesh",
        "document_ref": "AP-SCERT-2026-CAT",
    },
    {
        "id": "src_bieap_inter_2026",
        "board_or_state": "Andhra Pradesh Board of Intermediate Education (BIEAP)",
        "academic_year": "2026-2027",
        "textbook_title": "BIEAP Intermediate First & Second Year (MPC & BiPC) Syllabus Portal",
        "textbook_edition": "2026-2027 Official Portal Catalogue",
        "publication_source": "Board of Intermediate Education, Andhra Pradesh",
        "document_ref": "BIEAP-2026-CAT",
    },
    {
        "id": "src_scert_telangana_2024",
        "board_or_state": "SCERT Telangana",
        "academic_year": "2024-2025",
        "textbook_title": "Telangana State Board School Textbooks (Classes 1-10)",
        "textbook_edition": "2024 Edition",
        "publication_source": "Government of Telangana Department of Education",
        "document_ref": "SCERT-TS-2024-CAT",
    },
    {
        "id": "src_scert_telangana_2026",
        "board_or_state": "SCERT Telangana",
        "academic_year": "2026-2027",
        "textbook_title": "SCERT Telangana School Portal (Classes 1-10 — Pending Official PDF Ingestion)",
        "textbook_edition": "2026-2027 Official Portal Discovery",
        "publication_source": "State Council of Educational Research and Training, Telangana",
        "document_ref": "TS-SCERT-2026-PENDING",
    },
    {
        "id": "src_tgbie_inter_2026",
        "board_or_state": "Telangana Board of Intermediate Education (TGBIE)",
        "academic_year": "2026-2027",
        "textbook_title": "TGBIE Intermediate First & Second Year (Future Scope — Pending Ingestion)",
        "textbook_edition": "2026-2027 Future Scope Catalogue",
        "publication_source": "Telangana Board of Intermediate Education (TGBIE)",
        "document_ref": "TGBIE-2026-PENDING",
    },
    {
        "id": "src_telugu_akademi_inter_2024",
        "board_or_state": "Telangana & AP Board of Intermediate Education (TSBIE / BIEAP)",
        "academic_year": "2024-2025",
        "textbook_title": "Telugu Akademi Intermediate First & Second Year (MPC & BiPC)",
        "textbook_edition": "2024 Edition",
        "publication_source": "Telugu Akademi, Hyderabad",
        "document_ref": "TEL-AKAD-INTER-2024",
    },
]

# Legacy provenance review annotations: questionable pre-Phase-Z source combinations are
# explicitly flagged for human/ingestion review rather than falsely state-certified or silently deleted.
LEGACY_PROVENANCE_REVIEW_FLAGS = {
    "src_telugu_akademi_inter_2024": {
        "flag": "combined_ap_ts_source_needs_board_separation",
        "reason": "Legacy Telugu Akademi source combines TSBIE and BIEAP into one identifier; keep for history only and use src_bieap_inter_2026 / src_tgbie_inter_2026 going forward.",
        "requires_provenance_review": True,
    },
    "ncert_primary_with_telangana_translation": {
        "flag": "ncert_english_with_telangana_translation_stub_needs_state_verification",
        "reason": "Legacy school topics pair NCERT primary English source with SCERT Telangana Telugu translation stub; requires state-specific AP SCERT vs TS SCERT official verification.",
        "requires_provenance_review": True,
    },
}

VERIFIED_SUBJECTS = [
    # School Subjects (Classes 1 to 10)
    {"id": "subj_school_math", "name": "Mathematics", "education_level": "school", "group_stream": None},
    {"id": "subj_school_sci", "name": "Science", "education_level": "school", "group_stream": None},
    {"id": "subj_school_soc", "name": "Social Studies", "education_level": "school", "group_stream": None},
    {"id": "subj_school_eng", "name": "English", "education_level": "school", "group_stream": None},
    # Intermediate MPC Subjects
    {"id": "subj_inter_mpc_math", "name": "Mathematics", "education_level": "intermediate", "group_stream": "MPC"},
    {"id": "subj_inter_mpc_phy", "name": "Physics", "education_level": "intermediate", "group_stream": "MPC"},
    {"id": "subj_inter_mpc_chem", "name": "Chemistry", "education_level": "intermediate", "group_stream": "MPC"},
    # Intermediate BiPC Subjects
    {"id": "subj_inter_bipc_bot", "name": "Botany", "education_level": "intermediate", "group_stream": "BiPC"},
    {"id": "subj_inter_bipc_zoo", "name": "Zoology", "education_level": "intermediate", "group_stream": "BiPC"},
    {"id": "subj_inter_bipc_phy", "name": "Physics", "education_level": "intermediate", "group_stream": "BiPC"},
    {"id": "subj_inter_bipc_chem", "name": "Chemistry", "education_level": "intermediate", "group_stream": "BiPC"},
]

VERIFIED_TOPICS = [
    # ----------------------------------------------------
    # Class 8 Topics
    # ----------------------------------------------------
    {
        "id": "top_sci_8_cell",
        "source_id": "src_ncert_school_2024",
        "translation_source_id": "src_scert_telangana_2024",
        "subject_id": "subj_school_sci",
        "grade_or_year": 8,
        "chapter_number": 8,
        "chapter_title": "Cell – Structure and Functions",
        "chapter_title_telugu": "కణం – నిర్మాణం మరియు విధులు",
        "section_name": "Cell Membrane, Cytoplasm, Nucleus",
        "verified_formulas_json": None,
        "learning_objectives_json": json.dumps([
            "Identify cell as foundational unit of life",
            "Distinguish plant and animal cells",
            "Explain function of nucleus and cell membrane",
        ]),
        "concept_summary_json": json.dumps([
            {
                "concept": "Foundational Cell Theory",
                "summary": "Cells were first observed by Robert Hooke in cork slices (1665). All living organisms are made of single cells (unicellular) or multiple cells (multicellular).",
            },
            {
                "concept": "Cell Organelles and Boundaries",
                "summary": "Cell membrane is selectively permeable. Plant cells contain an outer cellulose cell wall for structural rigidity. Cytoplasm contains organelles.",
            },
            {
                "concept": "Nucleus & Genetic Material",
                "summary": "Nucleus is bounded by nuclear membrane containing chromosomes carrying genes (DNA units) that transmit parental characters to offspring.",
            },
        ]),
    },
    {
        "id": "top_math_8_linear",
        "source_id": "src_ncert_school_2024",
        "translation_source_id": "src_scert_telangana_2024",
        "subject_id": "subj_school_math",
        "grade_or_year": 8,
        "chapter_number": 2,
        "chapter_title": "Linear Equations in One Variable",
        "chapter_title_telugu": "ఏకచరరాశిలో రేఖీయ సమీకరణాలు",
        "section_name": "Solving Linear Equations and Transposition",
        "verified_formulas_json": json.dumps([
            "ax + b = c",
            "x = (c - b) / a",
        ]),
        "learning_objectives_json": json.dumps([
            "Solve linear equations with variable on one side",
            "Solve equations with variables on both sides",
            "Formulate linear equations from word problems",
        ]),
        "concept_summary_json": json.dumps([
            {
                "concept": "Linear Equation Definition",
                "summary": "An algebraic equation where the highest power of the variable is 1. Standard form: ax + b = c, where a != 0.",
            },
            {
                "concept": "Transposition Method",
                "summary": "Operations invert when crossing equality: addition becomes subtraction, multiplication becomes division.",
            },
        ]),
    },

    # ----------------------------------------------------
    # Class 9 Topics
    # ----------------------------------------------------
    {
        "id": "top_sci_9_motion",
        "source_id": "src_ncert_school_2024",
        "translation_source_id": "src_scert_telangana_2024",
        "subject_id": "subj_school_sci",
        "grade_or_year": 9,
        "chapter_number": 8,
        "chapter_title": "Motion",
        "chapter_title_telugu": "చలనం",
        "section_name": "Kinematic Equations and Velocity",
        "verified_formulas_json": json.dumps([
            "v = u + at",
            "s = ut + (1/2)at^2",
            "v^2 - u^2 = 2as",
            "v_avg = (u + v) / 2",
        ]),
        "learning_objectives_json": json.dumps([
            "Distinguish distance and displacement",
            "Differentiate speed and velocity",
            "Apply equations of uniformly accelerated motion",
        ]),
        "concept_summary_json": json.dumps([
            {
                "concept": "Distance vs Displacement",
                "summary": "Distance is total path length (scalar, always >= 0). Displacement is shortest distance from initial to final position (vector).",
            },
            {
                "concept": "Uniformly Accelerated Motion",
                "summary": "Motion in a straight line with constant acceleration satisfies the three fundamental kinematic formulas.",
            },
        ]),
    },
    {
        "id": "top_math_9_poly",
        "source_id": "src_ncert_school_2024",
        "translation_source_id": "src_scert_telangana_2024",
        "subject_id": "subj_school_math",
        "grade_or_year": 9,
        "chapter_number": 2,
        "chapter_title": "Polynomials",
        "chapter_title_telugu": "బహుపదులు",
        "section_name": "Factor Theorem and Remainder Theorem",
        "verified_formulas_json": json.dumps([
            "(x + y)^2 = x^2 + 2xy + y^2",
            "(x - y)^2 = x^2 - 2xy + y^2",
            "x^2 - y^2 = (x + y)(x - y)",
            "(x + a)(x + b) = x^2 + (a + b)x + ab",
        ]),
        "learning_objectives_json": json.dumps([
            "Define polynomials in one variable and degrees",
            "Apply Remainder Theorem and Factor Theorem",
            "Factorize quadratic polynomials using splitting middle term",
        ]),
        "concept_summary_json": json.dumps([
            {
                "concept": "Remainder Theorem",
                "summary": "If polynomial p(x) of degree >= 1 is divided by linear polynomial (x - a), the remainder is p(a).",
            },
            {
                "concept": "Factor Theorem",
                "summary": "(x - a) is a factor of p(x) if and only if p(a) = 0.",
            },
        ]),
    },

    # ----------------------------------------------------
    # Class 10 Topics
    # ----------------------------------------------------
    {
        "id": "top_math_10_quad",
        "source_id": "src_ncert_school_2024",
        "translation_source_id": "src_scert_telangana_2024",
        "subject_id": "subj_school_math",
        "grade_or_year": 10,
        "chapter_number": 4,
        "chapter_title": "Quadratic Equations",
        "chapter_title_telugu": "వర్గ సమీకరణాలు",
        "section_name": "Standard form and Quadratic formula",
        "verified_formulas_json": json.dumps([
            "ax^2 + bx + c = 0",
            "x = (-b ± sqrt(b^2 - 4ac)) / (2a)",
            "D = b^2 - 4ac",
        ]),
        "learning_objectives_json": json.dumps([
            "Recognize standard form of quadratic equation",
            "Find roots using factorization and quadratic formula",
            "Determine nature of roots using discriminant",
        ]),
        "concept_summary_json": json.dumps([
            {
                "concept": "Quadratic Standard Form",
                "summary": "ax^2 + bx + c = 0 with real coefficients a, b, c and a != 0.",
            },
            {
                "concept": "Nature of Roots via Discriminant",
                "summary": "D = b^2 - 4ac. If D > 0: two distinct real roots. If D = 0: two equal real roots (-b/2a). If D < 0: no real roots.",
            },
        ]),
    },
    {
        "id": "top_sci_10_light",
        "source_id": "src_ncert_school_2024",
        "translation_source_id": "src_scert_telangana_2024",
        "subject_id": "subj_school_sci",
        "grade_or_year": 10,
        "chapter_number": 10,
        "chapter_title": "Light – Reflection and Refraction",
        "chapter_title_telugu": "కాంతి – పరావర్తనం మరియు వక్రీభవనం",
        "section_name": "Spherical Mirrors, Snell's Law and Lenses",
        "verified_formulas_json": json.dumps([
            "1/f = 1/v + 1/u",
            "m = -v/u = h_i / h_o",
            "n = c / v",
            "1/f = 1/v - 1/u",
            "P = 1/f",
        ]),
        "learning_objectives_json": json.dumps([
            "Explain laws of reflection and mirror formula",
            "Construct ray diagrams for concave and convex mirrors",
            "Explain Snell's law and refractive index",
            "Apply lens formula and compute optical power in diopters",
        ]),
        "concept_summary_json": json.dumps([
            {
                "concept": "Mirror Formula and Sign Convention",
                "summary": "1/f = 1/v + 1/u. Distances measured in direction of incident ray are positive, opposite are negative. Concave focal length is negative, convex is positive.",
            },
            {
                "concept": "Snell's Law of Refraction",
                "summary": "sin(i) / sin(r) = constant = n_21 (relative refractive index). Light bends towards normal when entering optically denser medium.",
            },
            {
                "concept": "Lens Power",
                "summary": "Power P = 1/f (in meters), measured in Diopters (D). Convex lens power is positive, concave lens power is negative.",
            },
        ]),
    },
    {
        "id": "top_sci_10_chem",
        "source_id": "src_ncert_school_2024",
        "translation_source_id": "src_scert_telangana_2024",
        "subject_id": "subj_school_sci",
        "grade_or_year": 10,
        "chapter_number": 1,
        "chapter_title": "Chemical Reactions and Equations",
        "chapter_title_telugu": "రసాయన చర్యలు మరియు సమీకరణాలు",
        "section_name": "Balancing Equations, Types of Reactions and Redox",
        "verified_formulas_json": json.dumps([
            "Reactants -> Products",
            "2H_2 + O_2 -> 2H_2O",
            "Zn + H_2SO_4 -> ZnSO_4 + H_2",
            "CuO + H_2 -> Cu + H_2O",
        ]),
        "learning_objectives_json": json.dumps([
            "Balance chemical equations using law of conservation of mass",
            "Classify combination, decomposition, displacement, and double displacement reactions",
            "Distinguish oxidation and reduction (redox) reactions",
        ]),
        "concept_summary_json": json.dumps([
            {
                "concept": "Law of Conservation of Mass",
                "summary": "Mass can neither be created nor destroyed in a chemical reaction. Number of atoms of each element remains identical on reactant and product sides.",
            },
            {
                "concept": "Redox Reactions",
                "summary": "Oxidation is gain of oxygen or loss of electrons. Reduction is loss of oxygen or gain of electrons. Both occur simultaneously.",
            },
        ]),
    },

    # ----------------------------------------------------
    # Intermediate 1st Year Topics (MPC & BiPC)
    # ----------------------------------------------------
    {
        "id": "top_phy_inter1_motion",
        "source_id": "src_telugu_akademi_inter_2024",
        "translation_source_id": "src_telugu_akademi_inter_2024",
        "subject_id": "subj_inter_mpc_phy",
        "grade_or_year": 1,
        "chapter_number": 4,
        "chapter_title": "Laws of Motion",
        "chapter_title_telugu": "గమన నియమాలు",
        "section_name": "Newton's laws, Momentum, Friction",
        "verified_formulas_json": json.dumps([
            "F = ma",
            "dp/dt = F_ext",
            "f_s <= mu_s * N",
            "f_k = mu_k * N",
            "p = m * v",
        ]),
        "learning_objectives_json": json.dumps([
            "State Newton's three laws of motion",
            "Derive relation between force and momentum",
            "Distinguish static, kinetic and rolling friction",
        ]),
        "concept_summary_json": json.dumps([
            {
                "concept": "Newton's Second Law",
                "summary": "The rate of change of linear momentum is directly proportional to external impressed force: F = dp/dt = m(dv/dt) = ma.",
            },
            {
                "concept": "Conservation of Linear Momentum",
                "summary": "In an isolated system (F_ext = 0), total linear momentum is conserved: sum(m_i * v_i) = constant.",
            },
            {
                "concept": "Laws of Friction",
                "summary": "Static friction opposes impending motion (f_s <= mu_s * N). Kinetic friction opposes actual motion (f_k = mu_k * N). mu_s > mu_k.",
            },
        ]),
    },
    {
        "id": "top_chem_inter1_atomic",
        "source_id": "src_telugu_akademi_inter_2024",
        "translation_source_id": "src_telugu_akademi_inter_2024",
        "subject_id": "subj_inter_mpc_chem",
        "grade_or_year": 1,
        "chapter_number": 1,
        "chapter_title": "Atomic Structure",
        "chapter_title_telugu": "పరమాణు నిర్మాణం",
        "section_name": "Bohr Model, Quantum Numbers and Electronic Configuration",
        "verified_formulas_json": json.dumps([
            "E = h * nu",
            "c = lambda * nu",
            "1/lambda = R_H * (1/n_1^2 - 1/n_2^2)",
            "mvr = nh / (2*pi)",
            "lambda = h / (mv)",
        ]),
        "learning_objectives_json": json.dumps([
            "Explain Bohr's model of hydrogen atom and spectral lines",
            "Calculate energy and wavelength using Rydberg formula",
            "Explain de Broglie wavelength and Heisenberg uncertainty principle",
            "Apply Aufbau principle, Pauli exclusion principle, and Hund's rule",
        ]),
        "concept_summary_json": json.dumps([
            {
                "concept": "Bohr Postulates",
                "summary": "Electrons orbit in stationary orbits with quantized angular momentum L = mvr = nh/(2*pi). Energy is emitted or absorbed only during quantum transitions delta_E = h*nu.",
            },
            {
                "concept": "Quantum Numbers",
                "summary": "Four quantum numbers: Principal (n), Azimuthal (l = 0 to n-1), Magnetic (m_l = -l to +l), and Spin (m_s = +1/2, -1/2).",
            },
        ]),
    },
    {
        "id": "top_bot_inter1_living",
        "source_id": "src_telugu_akademi_inter_2024",
        "translation_source_id": "src_telugu_akademi_inter_2024",
        "subject_id": "subj_inter_bipc_bot",
        "grade_or_year": 1,
        "chapter_number": 1,
        "chapter_title": "The Living World",
        "chapter_title_telugu": "జీవ ప్రపంచం",
        "section_name": "Taxonomic Categories and Binomial Nomenclature",
        "verified_formulas_json": None,
        "learning_objectives_json": json.dumps([
            "Define characteristics of living organisms",
            "Explain binomial nomenclature rules established by ICBN",
            "Describe taxonomic hierarchy from species to kingdom",
            "Identify botanical gardens and herbaria as taxonomic aids",
        ]),
        "concept_summary_json": json.dumps([
            {
                "concept": "Binomial Nomenclature Rules",
                "summary": "Established by Carolus Linnaeus. Biological names are Latinized, first word is Genus (capitalized), second word is specific epithet (lowercase), italicized in print or underlined when handwritten.",
            },
            {
                "concept": "Taxonomic Hierarchy",
                "summary": "Ascending order: Species -> Genus -> Family -> Order -> Class -> Division (plants) -> Kingdom.",
            },
        ]),
    },
    {
        "id": "top_zoo_inter1_diversity",
        "source_id": "src_telugu_akademi_inter_2024",
        "translation_source_id": "src_telugu_akademi_inter_2024",
        "subject_id": "subj_inter_bipc_zoo",
        "grade_or_year": 1,
        "chapter_number": 1,
        "chapter_title": "Diversity of Living World",
        "chapter_title_telugu": "జీవ వైవిధ్యం",
        "section_name": "Animal Kingdom Classification, Symmetry and Coelom",
        "verified_formulas_json": None,
        "learning_objectives_json": json.dumps([
            "Explain biodiversity and principles of animal classification",
            "Distinguish levels of organization: cellular, tissue, organ, organ system",
            "Differentiate coelom types: acoelomate, pseudocoelomate, eucoelomate",
            "Classify symmetry: radial vs bilateral",
        ]),
        "concept_summary_json": json.dumps([
            {
                "concept": "Body Symmetry",
                "summary": "Radial symmetry: any plane passing through central axis divides into equal halves (Cnidaria, Echinodermata). Bilateral symmetry: single median plane divides into identical right and left halves (Annelids, Arthropods, Chordates).",
            },
            {
                "concept": "Coelom Classification",
                "summary": "Body cavity lined by mesoderm: Acoelomates (Platyhelminthes), Pseudocoelomates (Aschelminthes - mesoderm scattered pouches), Eucoelomates (Annelids to Chordates).",
            },
        ]),
    },

    # ----------------------------------------------------
    # Intermediate 2nd Year Topics (MPC & BiPC)
    # ----------------------------------------------------
    {
        "id": "top_math_inter2_circle",
        "source_id": "src_telugu_akademi_inter_2024",
        "translation_source_id": "src_telugu_akademi_inter_2024",
        "subject_id": "subj_inter_mpc_math",
        "grade_or_year": 2,
        "chapter_number": 1,
        "chapter_title": "Circle",
        "chapter_title_telugu": "వృత్తం",
        "section_name": "Equation of circle in standard and general form",
        "verified_formulas_json": json.dumps([
            "x^2 + y^2 = r^2",
            "(x - h)^2 + (y - k)^2 = r^2",
            "x^2 + y^2 + 2gx + 2fy + c = 0",
            "Center = (-g, -f)",
            "Radius r = sqrt(g^2 + f^2 - c)",
        ]),
        "learning_objectives_json": json.dumps([
            "Identify standard and general equation of a circle",
            "Compute center (-g, -f) with explicit negative signs preserved",
            "Calculate radius r = sqrt(g^2 + f^2 - c) where g^2 + f^2 - c >= 0",
        ]),
        "concept_summary_json": json.dumps([
            {
                "concept": "General Second Degree Equation for Circle",
                "summary": "Ax^2 + 2Hxy + By^2 + 2Gx + 2Fy + C = 0 represents a circle if and only if A = B != 0 and H = 0 (coefficient of xy is 0).",
            },
            {
                "concept": "Position of a Point",
                "summary": "Point P(x1, y1) relative to S = x^2 + y^2 + 2gx + 2fy + c: outside if S11 > 0, on circle if S11 = 0, inside if S11 < 0.",
            },
        ]),
    },
    {
        "id": "top_phy_inter2_charges",
        "source_id": "src_telugu_akademi_inter_2024",
        "translation_source_id": "src_telugu_akademi_inter_2024",
        "subject_id": "subj_inter_mpc_phy",
        "grade_or_year": 2,
        "chapter_number": 1,
        "chapter_title": "Electric Charges and Fields",
        "chapter_title_telugu": "విద్యుత్ ఆవేశాలు మరియు క్షేత్రాలు",
        "section_name": "Coulomb's Law, Electric Dipole and Gauss's Theorem",
        "verified_formulas_json": json.dumps([
            "F = (1 / (4*pi*epsilon_0)) * (q_1 * q_2) / r^2",
            "E = F / q_0",
            "phi = E * A * cos(theta)",
            "oint E . dA = q_enc / epsilon_0",
            "p = q * 2a",
        ]),
        "learning_objectives_json": json.dumps([
            "State Coulomb's inverse square law in electrostatics",
            "Define electric field intensity and electric dipole moment",
            "State and apply Gauss's law for symmetrical charge distributions",
            "Calculate electric flux through closed surfaces",
        ]),
        "concept_summary_json": json.dumps([
            {
                "concept": "Coulomb's Law",
                "summary": "Electrostatic force between two stationary point charges is directly proportional to product of magnitudes and inversely proportional to square of distance between them.",
            },
            {
                "concept": "Gauss's Law",
                "summary": "Total electric flux through any closed surface is 1/epsilon_0 times the net charge enclosed by the surface: oint E . dA = q_enc / epsilon_0.",
            },
        ]),
    },
    {
        "id": "top_bot_inter2_transport",
        "source_id": "src_telugu_akademi_inter_2024",
        "translation_source_id": "src_telugu_akademi_inter_2024",
        "subject_id": "subj_inter_bipc_bot",
        "grade_or_year": 2,
        "chapter_number": 1,
        "chapter_title": "Transport in Plants",
        "chapter_title_telugu": "మొక్కలలో రవాణా",
        "section_name": "Water Potential, Transpiration Pull and Phloem Translocation",
        "verified_formulas_json": json.dumps([
            "Psi_w = Psi_s + Psi_p",
        ]),
        "learning_objectives_json": json.dumps([
            "Explain diffusion, facilitated diffusion, and active transport",
            "Define water potential, solute potential, and pressure potential",
            "Describe mechanism of water absorption and transpiration pull",
            "Explain phloem translocation via mass flow hypothesis",
        ]),
        "concept_summary_json": json.dumps([
            {
                "concept": "Water Potential Equation",
                "summary": "Water potential Psi_w is determined by solute potential Psi_s (always negative) and pressure potential Psi_p (usually positive): Psi_w = Psi_s + Psi_p. Pure water at atmospheric pressure has Psi_w = 0.",
            },
            {
                "concept": "Cohesion-Tension Theory",
                "summary": "Transpiration pull driven by evaporation through stomata creates negative pressure tension, pulling continuous water column upwards via water molecule cohesion and adhesion.",
            },
        ]),
    },
    {
        "id": "top_zoo_inter2_human_rep",
        "source_id": "src_telugu_akademi_inter_2024",
        "translation_source_id": "src_telugu_akademi_inter_2024",
        "subject_id": "subj_inter_bipc_zoo",
        "grade_or_year": 2,
        "chapter_number": 2,
        "chapter_title": "Human Reproduction",
        "chapter_title_telugu": "మానవ ప్రత్యుత్పత్తి వ్యవస్థ",
        "section_name": "Gametogenesis, Menstrual Cycle and Embryonic Development",
        "verified_formulas_json": None,
        "learning_objectives_json": json.dumps([
            "Describe male and female reproductive systems",
            "Explain spermatogenesis and oogenesis",
            "Describe menstrual cycle phases: follicular, ovulatory, luteal",
            "Explain fertilization, blastocyst implantation, and embryonic development",
        ]),
        "concept_summary_json": json.dumps([
            {
                "concept": "Gametogenesis Hormonal Regulation",
                "summary": "Spermatogenesis is stimulated by LH (acting on Leydig cells to produce testosterone) and FSH (acting on Sertoli cells). Oogenesis is arrested at prophase-I until puberty.",
            },
            {
                "concept": "Menstrual Cycle Regulation",
                "summary": "Follicular phase (FSH stimulates follicle growth), Ovulation on ~day 14 triggered by LH surge, Luteal phase (corpus luteum secretes progesterone maintaining endometrium).",
            },
        ]),
    },
]

# Raw alias definitions (English, Telugu, and Tanglish) for seeded topics
RAW_ALIASES = [
    # Class 8 Science: Cell Structure
    ("top_sci_8_cell", "en-IN", "Cell – Structure and Functions", "title"),
    ("top_sci_8_cell", "en-IN", "Cell Structure", "synonym"),
    ("top_sci_8_cell", "en-IN", "Plant and Animal Cells", "concept"),
    ("top_sci_8_cell", "en-IN", "Cell Membrane and Nucleus", "concept"),
    ("top_sci_8_cell", "te-IN", "కణం – నిర్మాణం మరియు విధులు", "title"),
    ("top_sci_8_cell", "te-IN", "కణం నిర్మాణం", "synonym"),
    ("top_sci_8_cell", "te-IN", "వృక్ష కణం మరియు జంతు కణం", "concept"),
    ("top_sci_8_cell", "tanglish", "kanam nirmanam mariyu vidhulu", "transliteration"),
    ("top_sci_8_cell", "tanglish", "kanam nirmanam", "transliteration"),
    ("top_sci_8_cell", "tanglish", "cell structure and functions", "transliteration"),

    # Class 8 Math: Linear Equations
    ("top_math_8_linear", "en-IN", "Linear Equations in One Variable", "title"),
    ("top_math_8_linear", "en-IN", "Linear Equations", "synonym"),
    ("top_math_8_linear", "en-IN", "Solving Linear Equations", "concept"),
    ("top_math_8_linear", "te-IN", "ఏకచరరాశిలో రేఖీయ సమీకరణాలు", "title"),
    ("top_math_8_linear", "te-IN", "రేఖీయ సమీకరణాలు", "synonym"),
    ("top_math_8_linear", "tanglish", "ekachararaasilo rekhiya sameekaranalu", "transliteration"),
    ("top_math_8_linear", "tanglish", "linear equations in one variable", "transliteration"),
    ("top_math_8_linear", "tanglish", "rekhiya sameekaranalu", "transliteration"),

    # Class 9 Science: Motion
    ("top_sci_9_motion", "en-IN", "Motion", "title"),
    ("top_sci_9_motion", "en-IN", "Kinematics Class 9", "synonym"),
    ("top_sci_9_motion", "en-IN", "Equations of Motion", "concept"),
    ("top_sci_9_motion", "en-IN", "Distance and Displacement", "concept"),
    ("top_sci_9_motion", "te-IN", "చలనం", "title"),
    ("top_sci_9_motion", "te-IN", "గమన సమీకరణాలు", "concept"),
    ("top_sci_9_motion", "te-IN", "దూరం మరియు స్థానభ్రంశం", "concept"),
    ("top_sci_9_motion", "tanglish", "chalanam", "transliteration"),
    ("top_sci_9_motion", "tanglish", "gamana sameekaranalu", "transliteration"),
    ("top_sci_9_motion", "tanglish", "equations of motion class 9", "transliteration"),

    # Class 9 Math: Polynomials
    ("top_math_9_poly", "en-IN", "Polynomials", "title"),
    ("top_math_9_poly", "en-IN", "Factor Theorem and Remainder Theorem", "concept"),
    ("top_math_9_poly", "en-IN", "Algebraic Identities", "concept"),
    ("top_math_9_poly", "te-IN", "బహుపదులు", "title"),
    ("top_math_9_poly", "te-IN", "శేష సిద్ధాంతం", "concept"),
    ("top_math_9_poly", "te-IN", "కారక సిద్ధాంతం", "concept"),
    ("top_math_9_poly", "tanglish", "bahupadulu", "transliteration"),
    ("top_math_9_poly", "tanglish", "shesha siddhantam", "transliteration"),
    ("top_math_9_poly", "tanglish", "polynomials class 9", "transliteration"),

    # Class 10 Math: Quadratic Equations
    ("top_math_10_quad", "en-IN", "Quadratic Equations", "title"),
    ("top_math_10_quad", "en-IN", "Quadratic Formula", "synonym"),
    ("top_math_10_quad", "en-IN", "Roots of Quadratic Equation", "concept"),
    ("top_math_10_quad", "en-IN", "Discriminant", "concept"),
    ("top_math_10_quad", "te-IN", "వర్గ సమీకరణాలు", "title"),
    ("top_math_10_quad", "te-IN", "వర్గ సమీకరణం", "synonym"),
    ("top_math_10_quad", "te-IN", "విచక్షణి", "concept"),
    ("top_math_10_quad", "tanglish", "vargasameekaranalu", "transliteration"),
    ("top_math_10_quad", "tanglish", "varga sameekaranam", "transliteration"),
    ("top_math_10_quad", "tanglish", "quadratic equations class 10", "transliteration"),

    # Class 10 Science: Light
    ("top_sci_10_light", "en-IN", "Light – Reflection and Refraction", "title"),
    ("top_sci_10_light", "en-IN", "Mirror Formula and Lens Formula", "concept"),
    ("top_sci_10_light", "en-IN", "Snell's Law", "concept"),
    ("top_sci_10_light", "en-IN", "Refractive Index", "concept"),
    ("top_sci_10_light", "te-IN", "కాంతి – పరావర్తనం మరియు వక్రీభవనం", "title"),
    ("top_sci_10_light", "te-IN", "కాంతి పరావర్తనం", "synonym"),
    ("top_sci_10_light", "te-IN", "దర్పణ సూత్రం", "concept"),
    ("top_sci_10_light", "tanglish", "kaanti paraavartanam mariyu vakreebhavanam", "transliteration"),
    ("top_sci_10_light", "tanglish", "light reflection and refraction", "transliteration"),
    ("top_sci_10_light", "tanglish", "darpana sootram", "transliteration"),

    # Class 10 Science: Chemical Reactions
    ("top_sci_10_chem", "en-IN", "Chemical Reactions and Equations", "title"),
    ("top_sci_10_chem", "en-IN", "Balancing Chemical Equations", "concept"),
    ("top_sci_10_chem", "en-IN", "Redox Reactions", "concept"),
    ("top_sci_10_chem", "te-IN", "రసాయన చర్యలు మరియు సమీకరణాలు", "title"),
    ("top_sci_10_chem", "te-IN", "రసాయన సమీకరణాల తుల్యం", "concept"),
    ("top_sci_10_chem", "te-IN", "ఆక్సీకరణ మరియు క్షయకరణ", "concept"),
    ("top_sci_10_chem", "tanglish", "rasayana charyalu mariyu sameekaranalu", "transliteration"),
    ("top_sci_10_chem", "tanglish", "chemical reactions and equations", "transliteration"),
    ("top_sci_10_chem", "tanglish", "rasayana charyalu", "transliteration"),

    # Inter 1st Year Physics: Laws of Motion
    ("top_phy_inter1_motion", "en-IN", "Laws of Motion", "title"),
    ("top_phy_inter1_motion", "en-IN", "Newton's Laws of Motion", "synonym"),
    ("top_phy_inter1_motion", "en-IN", "Momentum and Friction", "concept"),
    ("top_phy_inter1_motion", "te-IN", "గమన నియమాలు", "title"),
    ("top_phy_inter1_motion", "te-IN", "న్యూటన్ గమన నియమాలు", "synonym"),
    ("top_phy_inter1_motion", "te-IN", "ద్రవ్యవేగ పరిరక్షణ నియమం", "concept"),
    ("top_phy_inter1_motion", "tanglish", "gamana niyamalu", "transliteration"),
    ("top_phy_inter1_motion", "tanglish", "newton gamana niyamalu", "transliteration"),
    ("top_phy_inter1_motion", "tanglish", "laws of motion inter 1st year", "transliteration"),

    # Inter 1st Year Chemistry: Atomic Structure
    ("top_chem_inter1_atomic", "en-IN", "Atomic Structure", "title"),
    ("top_chem_inter1_atomic", "en-IN", "Bohr Model of Hydrogen Atom", "concept"),
    ("top_chem_inter1_atomic", "en-IN", "Quantum Numbers", "concept"),
    ("top_chem_inter1_atomic", "te-IN", "పరమాణు నిర్మాణం", "title"),
    ("top_chem_inter1_atomic", "te-IN", "బోర్ పరమాణు నమూనా", "concept"),
    ("top_chem_inter1_atomic", "te-IN", "క్వాంటం సంఖ్యలు", "concept"),
    ("top_chem_inter1_atomic", "tanglish", "paramanu nirmanam", "transliteration"),
    ("top_chem_inter1_atomic", "tanglish", "bohr paramanu namoona", "transliteration"),
    ("top_chem_inter1_atomic", "tanglish", "atomic structure inter 1st year", "transliteration"),

    # Inter 1st Year Botany: Living World
    ("top_bot_inter1_living", "en-IN", "The Living World", "title"),
    ("top_bot_inter1_living", "en-IN", "Binomial Nomenclature", "concept"),
    ("top_bot_inter1_living", "en-IN", "Taxonomic Hierarchy", "concept"),
    ("top_bot_inter1_living", "te-IN", "జీవ ప్రపంచం", "title"),
    ("top_bot_inter1_living", "te-IN", "ద్వినామ నామకరణం", "concept"),
    ("top_bot_inter1_living", "te-IN", "వర్గీకరణ క్రమం", "concept"),
    ("top_bot_inter1_living", "tanglish", "jeeva prapancham", "transliteration"),
    ("top_bot_inter1_living", "tanglish", "dwinama namakaranam", "transliteration"),
    ("top_bot_inter1_living", "tanglish", "living world botany", "transliteration"),

    # Inter 1st Year Zoology: Diversity of Living World
    ("top_zoo_inter1_diversity", "en-IN", "Diversity of Living World", "title"),
    ("top_zoo_inter1_diversity", "en-IN", "Animal Classification", "synonym"),
    ("top_zoo_inter1_diversity", "en-IN", "Body Symmetry and Coelom", "concept"),
    ("top_zoo_inter1_diversity", "te-IN", "జీవ వైవిధ్యం", "title"),
    ("top_zoo_inter1_diversity", "te-IN", "జంతు వర్గీకరణ", "synonym"),
    ("top_zoo_inter1_diversity", "te-IN", "శరీర కుహరం", "concept"),
    ("top_zoo_inter1_diversity", "tanglish", "jeeva vaividhyam", "transliteration"),
    ("top_zoo_inter1_diversity", "tanglish", "jantu vargeekarana", "transliteration"),
    ("top_zoo_inter1_diversity", "tanglish", "diversity of living world zoology", "transliteration"),

    # Inter 2nd Year Math: Circle
    ("top_math_inter2_circle", "en-IN", "Circle", "title"),
    ("top_math_inter2_circle", "en-IN", "Equation of Circle", "synonym"),
    ("top_math_inter2_circle", "en-IN", "Center and Radius of Circle", "concept"),
    ("top_math_inter2_circle", "te-IN", "వృత్తం", "title"),
    ("top_math_inter2_circle", "te-IN", "వృత్త సమీకరణం", "synonym"),
    ("top_math_inter2_circle", "tanglish", "vrutham", "transliteration"),
    ("top_math_inter2_circle", "tanglish", "vrutha sameekaranam", "transliteration"),
    ("top_math_inter2_circle", "tanglish", "circle inter 2nd year", "transliteration"),

    # Inter 2nd Year Physics: Electric Charges
    ("top_phy_inter2_charges", "en-IN", "Electric Charges and Fields", "title"),
    ("top_phy_inter2_charges", "en-IN", "Coulomb's Law", "concept"),
    ("top_phy_inter2_charges", "en-IN", "Gauss's Law", "concept"),
    ("top_phy_inter2_charges", "te-IN", "విద్యుత్ ఆవేశాలు మరియు క్షేత్రాలు", "title"),
    ("top_phy_inter2_charges", "te-IN", "కూలూమ్ నియమం", "concept"),
    ("top_phy_inter2_charges", "te-IN", "గాస్ నియమం", "concept"),
    ("top_phy_inter2_charges", "tanglish", "vidyut aaveshalu mariyu kshetralu", "transliteration"),
    ("top_phy_inter2_charges", "tanglish", "coulomb niyamam", "transliteration"),
    ("top_phy_inter2_charges", "tanglish", "electric charges and fields inter", "transliteration"),

    # Inter 2nd Year Botany: Transport in Plants
    ("top_bot_inter2_transport", "en-IN", "Transport in Plants", "title"),
    ("top_bot_inter2_transport", "en-IN", "Water Potential", "concept"),
    ("top_bot_inter2_transport", "en-IN", "Transpiration Pull", "concept"),
    ("top_bot_inter2_transport", "te-IN", "మొక్కలలో రవాణా", "title"),
    ("top_bot_inter2_transport", "te-IN", "నీటి శక్మం", "concept"),
    ("top_bot_inter2_transport", "te-IN", "బాష్పోత్సేకం", "concept"),
    ("top_bot_inter2_transport", "tanglish", "mokkalalo ravana", "transliteration"),
    ("top_bot_inter2_transport", "tanglish", "neeti shakmam", "transliteration"),
    ("top_bot_inter2_transport", "tanglish", "transport in plants botany", "transliteration"),

    # Inter 2nd Year Zoology: Human Reproduction
    ("top_zoo_inter2_human_rep", "en-IN", "Human Reproduction", "title"),
    ("top_zoo_inter2_human_rep", "en-IN", "Gametogenesis and Menstrual Cycle", "concept"),
    ("top_zoo_inter2_human_rep", "en-IN", "Spermatogenesis and Oogenesis", "concept"),
    ("top_zoo_inter2_human_rep", "te-IN", "మానవ ప్రత్యుత్పత్తి వ్యవస్థ", "title"),
    ("top_zoo_inter2_human_rep", "te-IN", "శుక్రకణోత్పత్తి మరియు అండోత్పత్తి", "concept"),
    ("top_zoo_inter2_human_rep", "te-IN", "ఋతుచక్రం", "concept"),
    ("top_zoo_inter2_human_rep", "tanglish", "manava pratyutpatti vyavastha", "transliteration"),
    ("top_zoo_inter2_human_rep", "tanglish", "shukrakanotpatti", "transliteration"),
    ("top_zoo_inter2_human_rep", "tanglish", "human reproduction zoology", "transliteration"),
]

# Generate verified alias dictionaries
VERIFIED_ALIASES = [
    {
        "id": f"alias_{top_id}_{idx}",
        "topic_id": top_id,
        "language": lang,
        "alias_text": text,
        "alias_type": a_type,
        "normalized_text": normalize_alias_text(text),
    }
    for idx, (top_id, lang, text, a_type) in enumerate(RAW_ALIASES)
]

# Verified cross-stream curriculum mappings (TSBIE / BIEAP shared Intermediate Physics & Chemistry)
VERIFIED_STREAM_MAPPINGS = [
    {
        "id": "map_phy_inter1_motion_bipc",
        "topic_id": "top_phy_inter1_motion",
        "target_stream": "BiPC",
        "target_subject_id": "subj_inter_bipc_phy",
    },
    {
        "id": "map_chem_inter1_atomic_bipc",
        "topic_id": "top_chem_inter1_atomic",
        "target_stream": "BiPC",
        "target_subject_id": "subj_inter_bipc_chem",
    },
    {
        "id": "map_phy_inter2_charges_bipc",
        "topic_id": "top_phy_inter2_charges",
        "target_stream": "BiPC",
        "target_subject_id": "subj_inter_bipc_phy",
    },
]

async def _seed_curriculum_core(session: AsyncSession):
    # 1. Seed Sources
    for src in VERIFIED_SOURCES:
        existing = await session.get(CurriculumSource, src["id"])
        if not existing:
            session.add(CurriculumSource(**src))

    # 2. Seed Subjects
    for sub in VERIFIED_SUBJECTS:
        existing = await session.get(Subject, sub["id"])
        if not existing:
            session.add(Subject(**sub))

    await session.commit()

    # 3. Seed or Update Topics
    for top_data in VERIFIED_TOPICS:
        existing_top = await session.get(Topic, top_data["id"])
        if not existing_top:
            session.add(Topic(**top_data))
        else:
            # Update existing topics with Telugu titles, concept summaries, and translation sources if missing
            if not getattr(existing_top, "chapter_title_telugu", None) and top_data.get("chapter_title_telugu"):
                existing_top.chapter_title_telugu = top_data["chapter_title_telugu"]
            if not getattr(existing_top, "concept_summary_json", None) and top_data.get("concept_summary_json"):
                existing_top.concept_summary_json = top_data["concept_summary_json"]
            if not getattr(existing_top, "translation_source_id", None) and top_data.get("translation_source_id"):
                existing_top.translation_source_id = top_data["translation_source_id"]

    await session.commit()

    # 4. Seed Topic Aliases
    for alias_data in VERIFIED_ALIASES:
        norm = alias_data["normalized_text"]
        stmt = select(TopicAlias).where(
            TopicAlias.topic_id == alias_data["topic_id"],
            TopicAlias.language == alias_data["language"],
            TopicAlias.normalized_text == norm,
        )
        existing_alias = (await session.execute(stmt)).scalar_one_or_none()
        if not existing_alias:
            session.add(TopicAlias(**alias_data))

    await session.commit()

    # 5. Seed Cross-Stream Topic Mappings
    for sm_data in VERIFIED_STREAM_MAPPINGS:
        stmt = select(TopicStreamMapping).where(
            TopicStreamMapping.topic_id == sm_data["topic_id"],
            TopicStreamMapping.target_stream == sm_data["target_stream"],
        )
        existing_sm = (await session.execute(stmt)).scalar_one_or_none()
        if not existing_sm:
            session.add(TopicStreamMapping(**sm_data))

    await session.commit()


async def seed_curriculum(session: Optional[AsyncSession] = None):
    if session is not None:
        await _seed_curriculum_core(session)
    else:
        async with async_session_maker() as s:
            await _seed_curriculum_core(s)

    print("✅ Verified curriculum sources, subjects, topics, multilingual aliases, and cross-stream mappings successfully seeded.")

if __name__ == "__main__":
    asyncio.run(seed_curriculum())
