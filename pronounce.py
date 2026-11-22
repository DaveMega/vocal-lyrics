"""Silent letters & liaisons for the synced lyrics window ("Show silent letters").

Pure Python, no system tools. For every lyric word it returns character spans:
    "p" pronounced, "s" written but silent, "l" silent alone but sounded here because it
    links (liaison) into the next word, "m" a spelling marker inside a digraph (the u of qu/gu,
    the e of ge+a/o: it has no sound of its own but changes or belongs to its neighbour, so it
    is never painted red or hidden), "x" punctuation/digits.
plus a rough pronunciation for the hover tooltip and a `link` flag (draw a small ‿).

French: a rule-based grapheme engine (final -s/-t/-d/-x/-z/-p/-g, -ent verb endings vs nouns,
mute -e/-es, h, -er/-ez, qu/gu/ge, nasal vowels, exceptions, elision, likely liaisons).
Decisions: the n/m of a nasal vowel (an, on, in, ain...) is pronounced (it is part of the vowel);
the second letter of a double consonant (ll, tt, ss) is pronounced (one sound, not red);
an inner e that is often swallowed in speech (samedi) is NOT marked: only letters that are never said;
h is red whenever it adds nothing (homme, théâtre, rhume, chœur = k) and pronounced only inside ch = ʃ, ph, sh;
the letters of an elided word (l' d' j' m' n' s' t' c' qu' jusqu' lorsqu' puisqu' quelqu') are always said,
also when the lyrics split them into two tokens ("t'" + "ai", "j" + "'ai").
Audited against Wiktionary (WikiPron) and espeak-ng over ~20k frequent words; see docs/DECISIONS.md.
English: rules (kn, wr, mb, gh, magic e, -ed/-es...) checked against CMUdict when installed (pip
`cmudict`, optional) which also gives the tooltip pronunciation. Spanish: h, u in que/qui/gue/gui.
Italian: h, the spelling i in cia/cio/gia/gli+vowel.
"""
import re
import unicodedata

SUPPORTED = {"fr", "en", "es", "it"}
PRON_VERSION = 2  # bump when the marks change, so clients drop marks they computed earlier
LETTER = re.compile(r"[^\W\d_]+", re.UNICODE)
APOS = "'’ʼ`´"
VOW = set("aeiouyàâäéèêëîïôöùûüœæ")

# ------------------------------------------------------------------ French data
FR_EXC = {  # word -> (mask: '_' = silent letter, others = pronounced, IPA)
    "est": ("e__", "ɛ"), "et": ("e_", "e"), "es": ("e_", "ɛ"),
    "fils": ("fi_s", "fis"), "os": ("os", "ɔs"), "ours": ("ours", "uʁs"), "mars": ("mars", "maʁs"),
    "monsieur": ("mo_sieu_", "məsjø"), "messieurs": ("messieu__", "mesjø"),
    "second": ("secon_", "səɡɔ̃"), "seconde": ("second_", "səɡɔ̃d"), "secondes": ("second__", "səɡɔ̃d"),
    "automne": ("auto_n_", "otɔn"), "condamner": ("conda_ne_", "kɔ̃dane"), "condamné": ("conda_né", "kɔ̃dane"),
    "compter": ("com_te_", "kɔ̃te"), "compte": ("com_t_", "kɔ̃t"), "comptes": ("com_t__", "kɔ̃t"),
    "conte": ("cont_", "kɔ̃t"), "baptême": ("ba_têm_", "batɛm"), "sculpter": ("scul_te_", "skylte"),
    "sept": ("se_t", "sɛt"), "septième": ("se_tièm_", "sɛtjɛm"), "vingt": ("vin__", "vɛ̃"),
    "vingts": ("vin___", "vɛ̃"), "doigt": ("doi__", "dwa"), "doigts": ("doi___", "dwa"),
    "août": ("_oû_", "u"), "oignon": ("o_gnon", "ɔɲɔ̃"), "paon": ("pa_n", "pɑ̃"), "faon": ("fa_n", "fɑ̃"),
    "pays": ("pay_", "pei"), "yeux": ("yeu_", "jø"), "œufs": ("œu__", "ø"), "bœufs": ("bœu__", "bø"),
    "oeufs": ("oeu__", "ø"), "cerf": ("cer_", "sɛʁ"), "clef": ("cle_", "kle"), "nerf": ("ner_", "nɛʁ"),
    "gentil": ("genti_", "ʒɑ̃ti"), "outil": ("outi_", "uti"), "fusil": ("fusi_", "fyzi"),
    "sourcil": ("sourci_", "suʁsi"), "persil": ("persi_", "pɛʁsi"), "nombril": ("nombri_", "nɔ̃bʁi"),
    "eu": ("eu", "y"), "eus": ("eu_", "y"), "eut": ("eu_", "y"),
    "femme": ("femm_", "fam"), "femmes": ("femm__", "fam"), "hier": ("_ier", "jɛʁ"),
    "christ": ("c_rist", "kʁist"), "sud": ("sud", "syd"), "net": ("net", "nɛt"), "huit": ("_uit", "ɥit"),
    "dix": ("dix", "dis"), "six": ("six", "sis"), "cinq": ("cinq", "sɛ̃k"), "plomb": ("plom_", "plɔ̃"),
    "tabac": ("taba_", "taba"), "estomac": ("estoma_", "ɛstɔma"), "porc": ("por_", "pɔʁ"),
    "croc": ("cro_", "kʁo"), "escroc": ("escro_", "ɛskʁo"), "caoutchouc": ("caoutchou_", "kautʃu"),
    "ville": ("vill_", "vil"), "mille": ("mill_", "mil"), "tranquille": ("tranquill_", "tʁɑ̃kil"),
    "village": ("villag_", "vilaʒ"), "million": ("million", "miljɔ̃"), "aquarium": ("aquarium", "akwaʁjɔm"),
    "album": ("album", "albɔm"), "maximum": ("maximum", "maksimɔm"), "minimum": ("minimum", "minimɔm"),
    "rhum": ("r_um", "ʁɔm"), "parfum": ("parfum", "paʁfœ̃"), "examen": ("examen", "ɛɡzamɛ̃"),
    "amen": ("amen", "amɛn"), "fier": ("fier", "fjɛʁ"), "hiver": ("_iver", "ivɛʁ"), "enfer": ("enfer", "ɑ̃fɛʁ"),
    "amer": ("amer", "amɛʁ"), "super": ("super", "sypɛʁ"), "cancer": ("cancer", "kɑ̃sɛʁ"),
    "laser": ("laser", "lazɛʁ"), "hamster": ("_amster", "amstɛʁ"), "revolver": ("revolver", "ʁevɔlvɛʁ"),
    "vers": ("ver_", "vɛʁ"), "envers": ("enver_", "ɑ̃vɛʁ"), "travers": ("traver_", "tʁavɛʁ"),
    "univers": ("univer_", "ynivɛʁ"), "divers": ("diver_", "divɛʁ"), "pervers": ("perver_", "pɛʁvɛʁ"),
    "aujourd'hui": ("aujourd'_ui", "oʒuʁdɥi"), "oui": ("oui", "wi"), "eh": ("e_", "e"), "oh": ("o_", "o"),
    "ah": ("a_", "a"), "mœurs": ("mœurs", "mœʁs"), "sens": ("sens", "sɑ̃s"), "bus": ("bus", "bys"),
    "tennis": ("tennis", "tenis"), "hélas": ("_élas", "elas"), "jadis": ("jadis", "ʒadis"),
    "maïs": ("maïs", "mais"), "iris": ("iris", "iʁis"), "lys": ("lys", "lis"), "oasis": ("oasis", "ɔazis"),
    "cactus": ("cactus", "kaktys"), "virus": ("virus", "viʁys"), "bonus": ("bonus", "bɔnys"),
    "campus": ("campus", "kɑ̃pys"), "atlas": ("atlas", "atlas"), "as": ("as", "as"), "gaz": ("gaz", "ɡaz"),
    "quiz": ("quiz", "kwiz"), "index": ("index", "ɛ̃dɛks"), "lynx": ("lynx", "lɛ̃ks"), "sphinx": ("sphinx", "sfɛ̃ks"),
    "thorax": ("t_orax", "tɔʁaks"), "fax": ("fax", "faks"), "box": ("box", "bɔks"), "kit": ("kit", "kit"),
    "brut": ("brut", "bʁyt"), "chut": ("chut", "ʃyt"), "dot": ("dot", "dɔt"), "mat": ("mat", "mat"),
    "ouest": ("ouest", "wɛst"), "zinc": ("zinc", "zɛ̃ɡ"), "donc": ("donc", "dɔ̃k"), "cap": ("cap", "kap"),
    "stop": ("stop", "stɔp"), "top": ("top", "tɔp"), "club": ("club", "klœb"), "david": ("david", "david"),
    "respect": ("respe__", "ʁɛspɛ"), "aspect": ("aspe__", "aspɛ"), "suspect": ("suspe__", "syspɛ"),
    "instinct": ("instin__", "ɛ̃stɛ̃"), "prompt": ("prom__", "pʁɔ̃"), "exempt": ("exem__", "ɛɡzɑ̃"),
    "aiguille": ("aiguill_", "eɡɥij"), "linguiste": ("linguist_", "lɛ̃ɡɥist"), "équateur": ("équateur", "ekwatœʁ"),
    "orchestre": ("orchestr_", "ɔʁkɛstʁ"), "chœur": ("chœur", "kœʁ"), "chorale": ("choral_", "kɔʁal"),
    "écho": ("écho", "eko"), "technique": ("technique", "tɛknik"),
    "mesdames": ("me_dam__", "medam"), "rhinocéros": ("r_inocéros", "ʁinɔseʁɔs"),
    "bourg": ("bour_", "buʁ"), "faubourg": ("faubour_", "fobuʁ"), "symptôme": ("symptôm_", "sɛ̃ptom"), "abbaye": ("abbaye", "abei"), "ail": ("ail", "aj"),
}
FR_EXC["technique"] = ("tec_niqu_", "tɛknik")  # ch = k here
FR_EXC["écho"] = ("éc_o", "eko")
# mask: '_' silent, '*' spelling marker (u of qu/gu), any other char pronounced
FR_EXC["technique"] = ("tec_niq*_", "tɛknik")
FR_EXC["chœur"] = ("c_œur", "kœʁ"); FR_EXC["chœurs"] = ("c_œur_", "kœʁ"); FR_EXC["écho"] = ("éc_o", "eko")
FR_EXC["orchestre"] = ("orc_estr_", "ɔʁkɛstʁ"); FR_EXC["chorale"] = ("c_oral_", "kɔʁal")
FR_EXC["tranquille"] = ("tranq*ill_", "tʁɑ̃kil"); FR_EXC["tranquilles"] = ("tranq*ill__", "tʁɑ̃kil")
FR_EXC["michael"] = ("mic_ael", "mikaɛl")
FR_EXC["abbaye"] = ("abbay_", "abei")
FR_EXC.update({
    "cet": ("cet", "sɛt"), "but": ("but", "byt"), "gars": ("ga__", "ɡa"), "cul": ("cu_", "ky"),
    "saoul": ("s_ou_", "su"), "soûl": ("soû_", "su"), "pouls": ("pou__", "pu"), "clerc": ("cler_", "klɛʁ"),
    "rompt": ("rom__", "ʁɔ̃"), "interrompt": ("interrom__", "ɛ̃teʁɔ̃"), "corrompt": ("corrom__", "kɔʁɔ̃"),
    "longtemps": ("lon_tem__", "lɔ̃tɑ̃"), "almanach": ("almana__", "almana"),
    "lesquels": ("le_q*el_", "lekɛl"), "lesquelles": ("le_q*ell__", "lekɛl"), "desquels": ("de_q*el_", "dekɛl"),
    "desquelles": ("de_q*ell__", "dekɛl"), "auxquels": ("au_q*el_", "okɛl"), "auxquelles": ("au_q*ell__", "okɛl"),
    "flux": ("flu_", "fly"), "reflux": ("reflu_", "ʁəfly"), "afflux": ("afflu_", "afly"), "influx": ("influ_", "ɛ̃fly"),
    "tiers": ("tier_", "tjɛʁ"), "buts": ("bu__", "by"), "yaourt": ("yaourt", "jauʁt"), "fret": ("fret", "fʁɛt"), "oups": ("oups", "ups"), "zut": ("zut", "zyt"), "revers": ("rever_", "ʁəvɛʁ"), "éther": ("éther", "etɛʁ"),
    "cuiller": ("cuiller", "kɥijɛʁ"), "merguez": ("merguez", "mɛʁɡɛz"), "fez": ("fez", "fɛz"),
    "montréal": ("mon_réal", "mɔ̃ʁeal"), "oignons": ("o_gnon_", "ɔɲɔ̃"),
    "aiguë": ("aigu_", "eɡy"), "ambiguë": ("ambigu_", "ɑ̃biɡy"), "contiguë": ("contigu_", "kɔ̃tiɡy"),
    "exiguë": ("exigu_", "ɛɡziɡy"), "jean": ("j_an", "ʒɑ̃"), "jeanne": ("j_ann_", "ʒan"),
    "palmarès": ("palmarès", "palmaʁɛs"), "herpès": ("herpès", "ɛʁpɛs"), "aloès": ("aloès", "alɔɛs"),
    "match": ("match", "matʃ"), "zénith": ("zénit_", "zenit"),
})
for _w in ("processus consensus autobus omnibus opus prospectus terminus rictus humus sinus papyrus eucalyptus cursus "
           "lotus angélus chorus détritus hiatus mucus phallus fœtus foetus rébus tumulus tonus focus lapsus stimulus "
           "minus blocus vénus uranus pancréas albatros pathos cosmos tétanos gratis bis cassis myosotis pubis "
           "tournevis métis volubilis habitus campus corpus anus mix remix félix phénix phoenix astérix").split():
    FR_EXC.setdefault(_w, (_w, ""))
for _w in ("hyper cyber super poker joker hacker master leader thriller gangster bunker docker starter reporter "
           "scooter freezer speaker bulldozer outsider blazer roller mixer geyser trader dealer rocker rapper "
           "lucifer jupiter esther niger quaker water inter spencer hamburger manager bestseller").split():
    FR_EXC.setdefault(_w, (_w, ""))
for _w in ("internet basket set short sprint soft spot flirt kilt volt tilt zest transat accessit "
           "gang gong ping pong bang boomerang slang ginseng kong hong").split():
    FR_EXC.setdefault(_w, (_w, ""))
for _w, (_m, _i) in list(FR_EXC.items()):  # loanwords added above: initial h is still silent (hacker, hyper)
    if _w[0] == "h" and _m[0] == "h" and not _i:
        FR_EXC[_w] = ("_" + _m[1:], _i)

# -ent words that are NOT 3rd-person-plural verbs (final t silent, "en" = nasal)
ENT_NOUNS = set("""absent accent accident adolescent agent apparent ardent argent cent client comment compétent
conscient content continent convent couvent décent dent différent diligent divergent éloquent équivalent
évident excellent expédient fréquent gent impatient impertinent imprudent incident indifférent indolent
inconscient innocent insolent intelligent lent malcontent mécontent orient omnipotent opulent parent patient
pénitent permanent pertinent présent président prudent quotient récent régent serpent sergent souvent strident
succulent talent torrent transparent turbulent urgent vent violent ingrédient efficient récipient inconvénient
segment fragment pigment ferment""".split())
MENT_VERBS = set("""aiment sèment sement priment expriment impriment suppriment animent arment charment désarment
forment transforment informent enferment ferment affirment confirment calment alarment dorment endorment
consument fument parfument rament riment estiment""".split())
SUBJ_PL = {"ils", "elles", "qu'ils", "qu'elles"}
ENT_3SG = {"ressent", "consent", "pressent", "dément", "repent", "sent", "ment"}  # il ressent = /ʁəsɑ̃/
ENT_NOUNS |= set("""précédent conséquent occident concurrent cohérent incohérent coefficient laurent vincent florent
lorient adjacent ambivalent excédent subséquent émergent influent affluent confluent fluorescent contingent
récurrent fervent imminent éminent proéminent virulent somnolent grandiloquent""".split())
# qu / gu where the u IS said (/kw/, /ɡɥ/): never a marker
QU_SAID = ("aqua", "équa", "quadr", "quatuor", "quartz", "loquace", "quiz", "équidist", "équilat", "quinquag",
           "quetzal", "square")  # at the start of the word
QU_SAID_IN = ("adéqua", "équat", "ubiqu")  # anywhere
GU_SAID = ("linguis", "aiguill", "aiguis")
PRON_BEFORE_VERB = {"ils", "elles", "qui", "les", "se", "leur", "s", "nous", "vous", "me", "te", "y", "en", "ne", "n"}

# h aspiré (no liaison / elision before it)
H_ASP = ("hach", "haie", "haill", "hain", "hair", "haïr", "hall", "halt", "hamac", "hamburg", "hamea", "hameau",
         "hamp", "hanch", "handicap", "hangar", "hant", "happ", "harc", "hardi", "hareng", "hargn", "haricot",
         "harn", "harp", "hasard", "hât", "haus", "haut", "havre", "hériss", "hern", "hêtre", "heurt", "hibou",
         "hideu", "hiérarch", "hiss", "hoch", "hockey", "holland", "homard", "hongr", "honte", "hont", "hoquet",
         "hors", "hotte", "houill", "houl", "housse", "hublot", "hue", "huer", "huit", "hurl", "hutte", "hyène",
         "hagard", "halet", "hâl", "hamster", "hanneton", "handball", "harem", "haras", "harass", "hardes", "hasch",
         "hashtag", "hennir", "henniss", "héron", "heaume", "hippie", "hobby", "hold-up", "hooligan", "houblon",
         "houpp", "houspill", "houx", "huche", "huguenot", "humer", "hune", "hupp", "hurluberlu", "hussard",
         "hacker", "halal", "hochet", "hard", "hamburger", "hot-dog")
H_ASP_WORDS = {"hall", "halls", "hic", "hit", "hits", "hop", "huis", "hot", "hub", "hein"}
H_MUET_EXC = ("hallucin", "haltér", "haltèr")

# clitics that elide before a vowel: their letters are always said
FR_ELIDED = {"l", "d", "j", "m", "n", "s", "t", "c", "qu", "jusqu", "lorsqu", "puisqu", "presqu", "quelqu", "entr", "ç"}
# "tous" is a determiner (/tu/) before these; otherwise a pronoun (/tus/)
TOUS_DET_NEXT = {"les", "des", "ces", "mes", "tes", "ses", "nos", "vos", "leurs", "ceux", "deux", "trois", "quatre",
                 "cinq", "six", "sept", "huit", "neuf", "dix", "vingt", "cent", "ceux-là", "ceux-ci", "ce", "azimuts"}
SUBJ_ANY = {"je", "j", "tu", "il", "elle", "on", "ça", "nous", "vous", "ils", "elles", "qui", "ne", "n", "ce"}
FAIT_NOUN_PREV = {"le", "un", "ce", "du", "en", "au", "de", "si"}
PLURAL_DET = {"les", "des", "ces", "mes", "tes", "ses", "nos", "vos", "leurs", "aux", "deux", "trois", "quelques", "plusieurs"}

# words after which a liaison is (nearly) always made
FR_LIAISON = set("""les des ces mes tes ses nos vos leurs aux un aucun mon ton son quels quelles plusieurs certains
certaines quelques deux trois six dix vingt cent cents nous vous ils elles on en dans chez sans sous très trop
plus moins bien rien tout tous quand dont est sont c'est petit petits petite petites grand grands grande grandes
gros mauvais premier dernier ont aient avaient étaient beaucoup après depuis pas mais suis""".split())
FR_LIAISON -= {"pas", "mais", "ont", "aient", "avaient", "étaient", "beaucoup", "après", "depuis"}  # optional ones: keep the common
FR_LIAISON |= {"après", "ont"}  # (après, ils ont) are heard in songs and slow speech
NO_LIAISON_NEXT = {"oui", "onze", "onzième", "huit", "huitième", "yaourt", "yoga", "yacht", "ouistiti", "uhlan"}
LIAISON_SOUND = {"s": "z", "x": "z", "z": "z", "t": "t", "d": "t", "p": "p", "n": "n", "r": "ʁ", "g": "k", "f": "v"}

FR_SIMPLE = {"a": "a", "à": "a", "â": "ɑ", "i": "i", "î": "i", "ï": "i", "y": "i", "o": "o", "ô": "o", "u": "y",
             "û": "y", "ù": "y", "ü": "y", "é": "e", "è": "ɛ", "ê": "ɛ", "ë": "ɛ", "œ": "œ", "æ": "e",
             "b": "b", "d": "d", "f": "f", "j": "ʒ", "k": "k", "l": "l", "m": "m", "n": "n", "p": "p", "r": "ʁ",
             "t": "t", "v": "v", "w": "w", "z": "z", "q": "k", "ç": "s", "x": "ks"}


def _vg(s):
    """number of vowel groups in s (u after q, and u in gu+e/i, are not vowels)."""
    n, prev = 0, False
    for i, c in enumerate(s):
        v = c in VOW
        if c == "u" and i > 0 and (s[i - 1] == "q" or (s[i - 1] == "g" and i + 1 < len(s) and s[i + 1] in "eiéèêy")):
            v = False
        if v and not prev:
            n += 1
        prev = v
    return n


def _ent_is_verb(w, prev):
    if w in ENT_3SG and prev not in SUBJ_PL:
        return False
    if len(w) <= 4:
        return False  # dent, vent, cent, lent, ment, sent
    if w.endswith(("vient", "tient")):
        return False
    if prev in SUBJ_PL:
        return True
    if w in ENT_NOUNS:
        return False
    if w.endswith("ment"):
        if w in MENT_VERBS:
            return True
        stem = w[:-4]
        return bool(stem) and stem[-1] not in VOW and prev in PRON_BEFORE_VERB | {"qui"}
    return True


def _fr_tail(w, prev):
    """-> (core_end, set(silent idx), info dict). Decides the silent letters at the end of the word."""
    n = len(w)
    sil, e = set(), n
    info = {"after": ""}  # what follows the core: "er"/"ez"/"t"/"s"... for the vowel quality
    if w.endswith("ent") and _vg(w[:-3]) >= 1 and _ent_is_verb(w, prev):
        return n - 3, {n - 1, n - 2, n - 3}, {"after": "ent", "verb": True}
    after_s = False
    while e > 0:
        c = w[e - 1]
        p = w[e - 2] if e >= 2 else ""
        if c == "x" and e == n and e >= 2 and not after_s and (
                (p not in VOW and p != "x") or
                (p in "aeou" and (e < 3 or w[e - 3] not in "aeouœ") and not w.endswith("flux"))):
            break  # lynx, index, thorax, box, linux: x = /ks/  (but deux, faux, doux, flux)
        if c in "sx" and not (c == "s" and p == "s"):
            if e - 1 == 0:
                break
            sil.add(e - 1); e -= 1; after_s = True; info["after"] = "s"
            continue
        if c == "z":
            if p == "z" or (p and p not in VOW):
                break  # jazz, quartz, Metz: said
            sil.add(e - 1); e -= 1; info["after"] = "z"; break
        if c == "e" and e - 1 > 0:
            if _vg(w[:e - 1]) >= 1:
                sil.add(e - 1); e -= 1
            break
        if c == "t":
            if p == "s" or (p == "c" and w[:e] not in ("respect", "aspect", "suspect", "instinct", "distinct")) \
               or (p == "p" and e - 1 > 1):
                break  # test, direct, concept: said
            if w[:e] in ("kit", "transit", "déficit", "granit", "brut", "chut", "rut", "scout", "dot", "mat", "fat", "net", "huit", "sept"):
                break
            if p == "l" and not w[:e].endswith("ault"):
                break  # volt, kilt, tilt (but Renault)
            sil.add(e - 1); e -= 1; info["after"] = "t"
            if e >= 1 and w[e - 1] in "gc" and w[:e + 1] in ("doigt", "vingt", "respect", "aspect", "suspect", "instinct", "distinct"):
                sil.add(e - 1); e -= 1
            elif w[:e].endswith("aul"):
                sil.add(e - 1); e -= 1  # Renault, Foucault: /o/
            break
        if c == "d":
            if w[:e] in ("sud", "david", "bled", "raid", "stand", "lad", "caïd", "oued", "ad", "rad"):
                break
            sil.add(e - 1); e -= 1; info["after"] = "d"; break
        if c == "p":
            stem = w[:e]
            if p == "m" or (after_s and p == "r") or stem.endswith(("oup", "rop", "lop")) and stem not in ("flop",) \
               or stem in ("drap", "sirop", "galop", "trop", "loup", "coup"):
                sil.add(e - 1); e -= 1; info["after"] = "p"
            break
        if c == "g":
            if p == "n" and not (w[:e].endswith("ing") and not w[:e].endswith("oing") and e > 4):
                sil.add(e - 1); e -= 1; info["after"] = "g"  # sang, long, poing (but parking, camping)
            elif p == "r" and w[:e].endswith("bourg"):
                sil.add(e - 1); e -= 1  # Strasbourg, faubourg
            break
        if c == "b":
            if p == "m":
                sil.add(e - 1); e -= 1  # plomb, aplomb, Colomb
            break
        if c == "c":
            if p == "n" and w[:e] not in ("donc", "zinc"):
                sil.add(e - 1); e -= 1
            break
        if c == "r":
            # -er after a stem with a vowel: aimer, premier, jouer, tuer, foyer (r silent);
            # one-syllable fer, mer, ver, cher keep it (exceptions like amer, hiver are in FR_EXC)
            if p == "e" and e >= 3 and _vg(w[:e - 2]) >= 1:
                sil.add(e - 1); e -= 1; info["after"] = "er"
            break
        if c == "h" and e - 1 > 0:
            if p in "cps":
                break  # final ch / ph / sh: one sound (match, Joseph, flash)
            sil.add(e - 1); e -= 1
            if p == "t":
                break  # zénith, luth: h silent, t said
            continue
        break
    return e, sil, info


K_CH = ("psycho", "psycha", "psychia", "orchestr", "archéo", "archange", "archétyp", "archaï", "charism", "schizo", "choeur", "bacchan", "chiropr", "eucharist")  # ch = k


def _in_part(w, i, parts):
    """is position i inside one of the substrings `parts` of w?"""
    for x in parts:
        k = w.find(x)
        while k >= 0:
            if k <= i < k + len(x):
                return True
            k = w.find(x, k + 1)
    return False


def _fr_core(w, end, info, elided=False, marks=None):
    """Grapheme scan of w[:end] -> (silent idx set, IPA list). Letters after `end` are already silent.
    `marks` (a set) collects the spelling markers: u of qu/gu, e of ge+a/o/u."""
    sil, ipa = set(), []
    if marks is None:
        marks = set()
    i = 0
    nxt = lambda k: w[k] if k < len(w) else "#"  # "#" = end ("" would match every `in "..."` test)

    def nasal_ok(k):  # is the letter after the n/m at k a consonant (or end)?  -> nasal vowel
        c = nxt(k + 1)
        return c == "#" or (c not in VOW and c not in "nmh")

    while i < end:
        c = w[i]
        r = w[i:end]
        # ---------------- vowels
        if r.startswith("eau"):
            ipa.append("o"); i += 3; continue
        if i == 0 and w[:3] in ("emm", "enn"):
            ipa.append("ɑ̃"); i += 2; continue
        m = re.match(r"(ai|ei|oi|ie|ue|ui)(n|m)", r)
        if m and nasal_ok(i + 2):
            ipa.append({"ai": "ɛ̃", "ei": "ɛ̃", "oi": "wɛ̃", "ie": "jɛ̃", "ue": "ɥɛ̃", "ui": "ɥɛ̃"}[m.group(1)])
            i += 3; continue
        if r[:2] in ("an", "am", "en", "em", "on", "om", "un", "um", "in", "im", "yn", "ym", "ën") and nasal_ok(i + 1) \
           and not (r[0] in "aeiouy" and i > 0 and w[i - 1] in "aeiouéèê" and r[:2] in ("in", "im") and w[i - 1:i + 1] in ("oi", "ai", "ei")):
            v = {"a": "ɑ̃", "e": "ɑ̃", "o": "ɔ̃", "u": "œ̃", "i": "ɛ̃", "y": "ɛ̃", "ë": "ɛ̃"}[r[0]]
            if r[0] == "e" and i > 0 and w[i - 1] in "iéy":
                v = "ɛ̃"  # bien, européen
            ipa.append(v); i += 2; continue
        if r.startswith(("aill", "eill", "ouill", "euill", "œill", "ueill")):
            k = r.index("ill")
            ipa.append({"a": "aj", "e": "ɛj", "o": "uj", "u": "œj", "œ": "œj"}[r[0] if r[0] != "u" else "u"]); i += k + 3; continue
        if r in ("ail", "eil", "euil", "ouil", "ueil", "œil"):
            ipa.append({"ail": "aj", "eil": "ɛj", "euil": "œj", "ouil": "uj", "ueil": "œj", "œil": "œj"}[r]); i = end; continue
        if r.startswith("ill") and i > 0:
            ipa.append("ij"); i += 3; continue
        for dg, ph in (("aî", "ɛ"), ("ai", "ɛ"), ("ei", "ɛ"), ("ay", "ɛj"), ("au", "o"), ("oî", "wa"), ("oi", "wa"),
                       ("oy", "waj"), ("où", "u"), ("oû", "u"), ("ou", "u"), ("œu", "ø"), ("eû", "ø"), ("eu", "ø")):
            if r.startswith(dg):
                ipa.append(ph); i += len(dg); break
        else:
            dg = None
        if dg:
            continue
        if c == "e":
            rest = w[i + 1:end]
            if i + 1 == end and info.get("after") in ("er", "z", "d"):
                ipa.append("e")
            elif i + 1 == end and info.get("after"):
                ipa.append("ɛ" if info["after"] == "t" else "e")
            elif i + 1 == end:
                ipa.append("ə")
            elif len(rest) >= 2 and rest[0] not in VOW and rest[1] not in VOW and rest[:2] not in ("ch", "ph", "th", "gn") \
                    and (rest[1] not in "lrh" or rest[0] == rest[1]) or (len(rest) == 1 and rest not in VOW):
                ipa.append("ɛ")
            else:
                ipa.append("ə")
            i += 1; continue
        if c in "iîïy" and nxt(i + 1) in VOW and i + 1 < end:
            ipa.append("j"); i += 1; continue
        if c in "uû" and nxt(i + 1) in "iîe" and i + 1 < end:
            ipa.append("ɥ"); i += 1; continue
        if c == "o" and (i + 1 == end or (nxt(i + 1) not in VOW and i + 2 < end and nxt(i + 2) not in VOW)):
            ipa.append("o" if i + 1 == end else "ɔ"); i += 1; continue
        # ---------------- consonants
        if r.startswith("ch"):
            if r.startswith(("chr", "chl", "chœ", "chor", "chn", "cht", "chm", "chao")) or _in_part(w, i, K_CH):
                ipa.append("k"); sil.add(i + 1)  # chœur, Christ: ch = k, the h adds nothing
            else:
                ipa.append("ʃ")
            i += 2; continue
        if r.startswith(("ph", "sh")):
            ipa.append("f" if c == "p" else "ʃ"); i += 2; continue
        if r.startswith(("th", "rh")):
            ipa.append("t" if c == "t" else "ʁ"); sil.add(i + 1); i += 2; continue
        if r.startswith("gn"):
            ipa.append("ɲ"); i += 2; continue
        if r.startswith("qu") or (r == "q" and w[i:i + 2] == "qu"):
            if (w.startswith(QU_SAID) and i <= 1 and "quadrill" not in w) or any(x in w for x in QU_SAID_IN):
                ipa.append("kw"); i += 2; continue
            ipa.append("k"); marks.add(i + 1); i += 2; continue
        if r.startswith(("guë", "guï")):
            ipa.append("ɡy" if r.startswith("guë") else "ɡɥ")
            if r.startswith("guë"):
                sil.add(i + 2); i += 3
            else:
                i += 2
            continue
        if r.startswith("gu") and nxt(i + 2) in "eiéèêy" and i + 2 <= len(w):
            if any(x in w for x in GU_SAID):
                ipa.append("ɡɥ"); i += 2; continue
            ipa.append("ɡ"); marks.add(i + 1); i += 2; continue
        if r.startswith("ge") and nxt(i + 2) in "aoâô":  # (geu = ʒ + eu: courageux, nageur)
            ipa.append("ʒ"); marks.add(i + 1); i += 2; continue
        if c == "c":
            ipa.append("s" if nxt(i + 1) in "eiéèêyî" else "k"); i += 1; continue
        if c == "g":
            ipa.append("ʒ" if nxt(i + 1) in "eiéèêyî" else "ɡ"); i += 1; continue
        if c == "s":
            if nxt(i + 1) == "s":
                ipa.append("s"); i += 2; continue
            if nxt(i + 1) == "c" and nxt(i + 2) in "eiéèy":
                ipa.append("s"); i += 2; continue
            ipa.append("z" if i > 0 and w[i - 1] in VOW and nxt(i + 1) in VOW else "s"); i += 1; continue
        if c == "t" and r.startswith("tion") and i > 0 and w[i - 1] not in "sx":
            ipa.append("s"); i += 1; continue
        if c == "x":
            ipa.append("ɡz" if i > 0 and w[i - 1] == "e" and i == 1 and nxt(i + 1) in VOW else
                       ("z" if w.startswith(("deuxi", "sixi", "dixi")) else "ks")); i += 1; continue
        if c == "h":
            sil.add(i); i += 1; continue
        if i + 1 < end and nxt(i + 1) == c and c not in VOW:  # double consonant: one sound
            ipa.append(FR_SIMPLE.get(c, c)); i += 2; continue
        if c == "e":
            ipa.append("ə"); i += 1; continue
        ipa.append(FR_SIMPLE.get(c, c)); i += 1
    return sil, ipa


SILENT_INNER = [(re.compile(r"m(p)t"), ("symptôm", "rédempt", "exempti", "péremptoir", "somptu", "omption",
                                         "impromptu", "présompt", "assompt", "consompt", "contempt")),
                (re.compile(r"^(?:quatre-)?vin(g)t."), ()), (re.compile(r"^doi(g)t"), ()),
                (re.compile(r"^mon(t)(?:réal|pellier|parnasse|martre|marsan|golfier|béliard)"), ()),
                (re.compile(r"^(?:re)?ba(p)t"), ()), (re.compile(r"scul(p)t"), ()), (re.compile(r"^(?:con)?da(m)n"), ())]


def _mask_kinds(mask):
    return ["s" if ch == "_" else ("m" if ch == "*" else "p") for ch in mask]


def _exc_ipa(w, ipa):
    if ipa:
        return ipa
    _, ph = _fr_core(w, len(w), {"after": ""})
    return "".join(ph)


def fr_word(w, prev="", elided=False):
    """w: lowercase letters only. -> (mask list of 'p'/'s'/'m', ipa str, liaison candidate index or None)"""
    if w not in FR_EXC and w.endswith(("s", "x")) and w[:-1] in FR_EXC and FR_EXC[w[:-1]][0][-1:] != "_" + "x":
        mask, ipa = FR_EXC[w[:-1]]
        m = _mask_kinds(mask) + ["s"]
        return m, _exc_ipa(w[:-1], ipa), len(w) - 1
    if w in FR_EXC:
        mask, ipa = FR_EXC[w]
        m = _mask_kinds(mask)
        cand = len(w) - 1 if m[-1] == "s" and w[-1] in LIAISON_SOUND else None
        return m, _exc_ipa(w, ipa), cand
    if elided and w == "c":
        return ["p"], "s", None  # c'est = /sɛ/
    if elided:
        end, sil, info = len(w), set(), {}
    else:
        end, sil, info = _fr_tail(w, prev)
    marks = set()
    csil, ipa = _fr_core(w, end, info, elided, marks)
    sil |= csil
    inner = []
    for rx, skip in SILENT_INNER:
        mm = rx.search(w)
        if mm and not w.startswith(skip) and not any(k in w for k in skip):
            sil.add(mm.start(1))
            inner.append(mm.start(1))
    # an e right after a vowel, before -ment or r+vowel, is never said: paiement, dévouement, jouera, tuerie
    mute_e = [k for k in range(1, end) if w[k] == "e" and k not in sil and w[k - 1] in "iuéyï"
              and not (w[k - 1] == "u" and k >= 2 and w[k - 2] in "qg")
              and (w[k + 1:k + 5] == "ment" or (w[k + 1:k + 2] == "r" and k + 2 < end and w[k + 2] in VOW))]
    sil |= set(mute_e)
    drop = {k for k in inner + mute_e if k < end}
    if drop:  # tooltip: read the word again without the inner silent letters (automne -> autone)
        w2 = "".join(c for k, c in enumerate(w) if k not in drop)
        _, ipa = _fr_core(w2, end - len(drop), info, elided)
    m = ["s" if k in sil else ("m" if k in marks else "p") for k in range(len(w))]
    ipa = "".join(ipa)
    if w.endswith("ing") and m[-1] == "p" and ipa.endswith("ɛ̃ɡ"):
        ipa = ipa[:-3] + "iŋ"  # parking, camping
    cand = None
    if w and m[-1] == "s" and w[-1] in LIAISON_SOUND:
        cand = len(w) - 1
    elif w and w[-1] in "nm" and m[-1] == "p" and len(w) > 1 and w[-2] in VOW:
        cand = len(w) - 1  # un‿ami, on‿a, bien‿aimé
    elif w.endswith("er") and info.get("after") == "er":
        cand = len(w) - 1
    return m, ipa, cand


def _starts_vowel_fr(tok):
    t = _letters_lower(tok)
    if not t or t in NO_LIAISON_NEXT:
        return False
    if t[0] == "h":
        if t.startswith("héro") and not t.startswith("héroï"):
            return False  # les héros (h aspiré) but l'héroïne
        if t in H_ASP_WORDS:
            return False
        if t.startswith(H_MUET_EXC):
            return True
        return not t.startswith(H_ASP)
    if t[0] == "y":
        return t not in ("yaourt", "yoga", "yacht")
    return t[0] in VOW


def _letters_lower(tok):
    tok = tok.lower()
    m = LETTER.search(tok)
    return m.group(0) if m else ""


# ------------------------------------------------------------------ English
ARPA = {"AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ", "AY": "aɪ", "B": "b", "CH": "tʃ", "D": "d", "DH": "ð",
        "EH": "ɛ", "ER": "ɝ", "EY": "eɪ", "F": "f", "G": "ɡ", "HH": "h", "IH": "ɪ", "IY": "i", "JH": "dʒ", "K": "k",
        "L": "l", "M": "m", "N": "n", "NG": "ŋ", "OW": "oʊ", "OY": "ɔɪ", "P": "p", "R": "r", "S": "s", "SH": "ʃ",
        "T": "t", "TH": "θ", "UH": "ʊ", "UW": "u", "V": "v", "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ"}
_CMU = None


def _cmu():
    global _CMU
    if _CMU is None:
        try:
            import cmudict  # optional, pure Python (pip install cmudict)
            _CMU = cmudict.dict()
        except Exception:
            _CMU = {}
    return _CMU


def cmu_available():
    return bool(_cmu())


def _arpa_ipa(ph):
    if sum(p[-1].isdigit() for p in ph) <= 1:
        ph = [re.sub(r"\d", "0" if False else "", p) for p in ph]
    out = []
    for p in ph:
        base, st = re.match(r"([A-Z]+)(\d?)", p).groups()
        s = ARPA.get(base, base.lower())
        if base == "AH" and st == "0":
            s = "ə"
        if base == "ER" and st == "0":
            s = "ɚ"
        out.append(("ˈ" if st == "1" else "") + s)
    return "".join(out)


EN_RULES = [  # (regex on the lowercase word, group numbers that are silent)
    (r"^(k)n", 1), (r"^(g)n", 1), (r"^(w)r", 1), (r"^(p)[sn]", 1), (r"^g(h)", 1), (r"^r(h)", 1),
    (r"^(w)ho(?:m|se|le|lly)?$", 1), (r"^w(h)(?!o)", 1), (r"^ex(h)", 1),
    (r"^(h)(?:our|onest|onor|onour|eir)", 1), (r"m(b)s?$", 1), (r"m(b)(?:ed|ing|er|ers)$", 1),
    (r"(b)t", 1), (r"m(n)s?$", 1), (r"[aeiou](gh)(?![aeiouy])", 1), (r"s(t)(?:le|les|led|en|ens|ened|ening)$", 1),
    (r"f(t)en", 1), (r"^chris(t)m", 1), (r"a(l)(?:k|ks|ked|king|m|ms|f|ves?)$", 1), (r"ou(l)d(?:n|$)", 1),
    (r"o(l)k", 1), (r"^sa(l)mon", 1), (r"s(c)(?:e|i|y)", 1), (r"^g(u)[aeiy]", 1), (r"g(u)(e)s?$", (1, 2)),
    (r"q(u)(e)s?$", (1, 2)), (r"^b(u)(?:ild|ilt|y|oy)", 1), (r"^g(u)y", 1), (r"^t(w)o$", 1), (r"^s(w)ord", 1),
    (r"^ans(w)er", 1), (r"^i(s)l", 1), (r"^ai(s)le", 1), (r"^we(d)nes", 1), (r"^han(d)some", 1), (r"^san(d)wich", 1),
    (r"^recei(p)t", 1), (r"^cu(p)board", 1), (r"^ras(p)berr", 1), (r"^bus(i)ness", 1), (r"^colu(m)", 0),
]
EN_GH_SAID = {"enough", "tough", "rough", "cough", "laugh", "laughs", "laughed", "laughing", "laughter", "trough",
              "draught", "tougher", "roughly", "coughing"}
EN_E_SAID = {"be", "he", "me", "we", "she", "the", "ye", "re", "maybe", "recipe", "karate", "acne", "simile",
             "apostrophe", "catastrophe", "anemone", "sesame", "coyote", "adobe", "ukulele", "café", "cafe"}
EN_FR_T = {"ballet", "buffet", "debut", "depot", "gourmet", "bouquet", "beret", "chalet", "valet", "rapport",
           "ricochet", "duvet", "croquet", "cabaret", "filet", "sachet"}


def en_word(w):
    m = ["p"] * len(w)
    for pat, grp in EN_RULES:
        mm = re.search(pat, w)
        if not mm or not grp:
            continue
        if pat.startswith("[aeiou](gh)") and w in EN_GH_SAID:
            continue
        for g in (grp if isinstance(grp, tuple) else (grp,)):
            for k in range(mm.start(g), mm.end(g)):
                m[k] = "s"
    if w in EN_FR_T:
        m[-1] = "s"
    pron = _cmu().get(w)
    ph = pron[0] if pron else None
    isv = lambda p: p[-1].isdigit()
    # magic / mute final e (make, table, come): silent unless the dictionary says it is a vowel sound
    if len(w) >= 3 and w.endswith("e") and w[-2] not in "aeiouy" and _vg_en(w[:-1]) >= 1 and w not in EN_E_SAID:
        if not (ph and isv(ph[-1])):
            m[-1] = "s"
    # -es / -ed: e silent when no extra syllable (makes, loved) but said in faces, wanted
    if len(w) >= 4 and w[-2:] in ("es", "ed") and w[-3] not in "aeiouy" and w not in EN_E_SAID:
        if ph:
            silent = len(ph) >= 2 and not isv(ph[-2])
        else:
            silent = (w[-2:] == "es" and w[-3] not in "sxzcg" and w[-4:-2] not in ("ch", "sh")) or \
                     (w[-2:] == "ed" and w[-3] not in "td")
        if silent:
            m[-2] = "s"
    return m, (_arpa_ipa(ph) if ph else "")


def _vg_en(s):
    return len(re.findall(r"[aeiouy]+", s))


# ------------------------------------------------------------------ Spanish / Italian
def es_word(w):
    m = ["p"] * len(w)
    for k, c in enumerate(w):
        if c == "h" and not (k > 0 and w[k - 1] == "c"):
            m[k] = "s"
        if c == "u" and k > 0 and w[k - 1] in "qg" and k + 1 < len(w) and w[k + 1] in "eiéí":
            m[k] = "s"
    return m, ""


def it_word(w):
    m = ["p"] * len(w)
    for k, c in enumerate(w):
        if c == "h":
            m[k] = "s"
        if c == "i" and k > 0 and w[k - 1] in "cgl" and k + 1 < len(w) and w[k + 1] in "aeouàèòù":
            if w[k - 1] == "l" and not (k > 1 and w[k - 2] == "g"):
                continue
            final = k + 2 == len(w)
            if final and w[k + 1] == "a" and w[k - 1] in "cg" and w[k - 2:k - 1] not in ("i", "n", "g", "c"):
                continue  # farmacia, magia: the i is stressed
            if w[k + 1] == "e" and w[k - 1] == "g" and not final:
                continue
            m[k] = "s"
    return m, ""


# ------------------------------------------------------------------ public API
def _split_token(tok):
    """-> list of (start, end, letters) letter runs inside a token."""
    return [(mm.start(), mm.end(), mm.group(0)) for mm in LETTER.finditer(tok)]


def _spans(tok, kinds):
    out = []
    for ch, k in zip(tok, kinds):
        if out and out[-1][1] == k:
            out[-1][0] += ch
        else:
            out.append([ch, k])
    return out


def analyze_line(words, lang):
    """words: list of word strings (one lyric line). -> list of dicts {s: spans, ipa, link, sil}"""
    lang = (lang or "").lower()[:2]
    res = []
    if lang not in SUPPORTED:
        return [{"s": [[w, "p"]], "ipa": "", "link": False} for w in words]
    toks = [unicodedata.normalize("NFC", w or "") for w in words]
    prev_word = ""
    cands = []
    for ti, tok in enumerate(toks):
        low = tok.lower()
        kinds = ["x"] * len(tok)
        ipas = []
        runs = _split_token(low)
        cand_pos = None
        nxt_tok = toks[ti + 1].strip() if ti + 1 < len(toks) else ""
        prev2 = _letters_lower(toks[ti - 2]) if ti >= 2 else ""
        obj_verb = prev2 in SUBJ_ANY  # "il le fait", "je le sens": le/en is an object pronoun
        for ri, (a, b, lw) in enumerate(runs):
            last_run = ri == len(runs) - 1
            # elision: l'amour, and the same split over two tokens ("t'" + "ai", "j" + "'ai")
            elided = (b < len(low) and low[b] in APOS and (ri + 1 < len(runs) or (last_run and nxt_tok[:1].isalpha()))) \
                or (lang == "fr" and last_run and b == len(low.rstrip()) and nxt_tok[:1] in APOS and lw in FR_ELIDED)
            if lang == "fr":
                if low in FR_EXC and len(runs) > 1:  # aujourd'hui
                    mask, ipa = FR_EXC[low]
                    for k, kk in enumerate(_mask_kinds(mask)):
                        kinds[k] = "x" if low[k] in APOS else kk
                    ipas = [ipa]; cand_pos = None
                    break
                # est-ce: s said;  Est (direction) in mid-line: st said
                nxt_run = runs[ri + 1][2] if ri + 1 < len(runs) else ""
                if lw == "est" and nxt_run == "ce":
                    m, ipa, cand = ["p", "p", "s"], "ɛs", None
                elif lw == "est" and tok[a:b] == "Est" and ti > 0:
                    m, ipa, cand = ["p", "p", "p"], "ɛst", None
                elif lw == "tous" and ti == len(toks) - 1 or (lw == "tous" and re.search(r"[,.;:!?]$", tok)):
                    m, ipa, cand = ["p"] * 4, "tus", None
                elif lw in ("six", "dix") and ti + 1 < len(toks) and not _starts_vowel_fr(toks[ti + 1]) and not re.search(r"[,.;:!?]$", tok):
                    m, ipa, cand = ["p", "p", "s"], lw[0] + "i", None
                elif lw in ("six", "dix") and last_run:
                    m, ipa, cand = ["p", "p", "p"], lw[0] + ("i" if _starts_vowel_fr(nxt_tok) else "is"), 2  # /s/, /z/ in liaison
                elif lw == "as" and prev_word not in ("un", "les", "des", "ces", "deux", "trois", "quatre"):
                    m, ipa, cand = ["p", "s"], "a", 1  # tu as, tu m'as dit (verb); un as = /as/
                elif lw == "huit" and ti + 1 < len(toks) and not _starts_vowel_fr(toks[ti + 1]) and not re.search(r"[,.;:!?]$", tok):
                    m, ipa, cand = ["s", "p", "p", "s"], "ɥi", None
                elif lw == "plus" and (prev_word in ("en", "de") or (prev_word in ("le", "au", "un") and (
                        ti == len(toks) - 1 or re.search(r"[,.;:!?…]$", tok)))):
                    m, ipa, cand = ["p"] * 4, "plys", None  # en plus, de plus, (au) plus.
                elif lw == "tous" and last_run and ti + 1 < len(toks) and not re.search(r"[,.;:!?…]$", tok) \
                        and _letters_lower(toks[ti + 1]) not in TOUS_DET_NEXT:
                    m, ipa, cand = ["p"] * 4, "tus", None  # pronoun: ils sont tous là, tous ensemble
                elif lw == "fait" and prev_word in FAIT_NOUN_PREV and last_run and not (obj_verb and prev_word in ("le", "en")):
                    m, ipa, cand = ["p"] * 4, "fɛt", None  # le fait, en fait, au fait
                elif lw == "os" and prev_word in PLURAL_DET:
                    m, ipa, cand = ["p", "s"], "o", None  # les os = /lezo/
                elif lw == "sens" and (prev_word in ("je", "tu", "ne", "n", "me", "m", "te", "t", "se", "s") or (
                        obj_verb and prev_word in ("le", "la", "l", "les", "en", "y", "lui", "leur"))):
                    m, ipa, cand = ["p", "p", "p", "s"], "sɑ̃", 3  # je sens, tu te sens (verb)
                elif lw == "vingt" and nxt_run in ("deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf") \
                        and not (ri > 0 and runs[ri - 1][2] == "quatre"):
                    m, ipa, cand = ["p", "p", "p", "s", "p"], "vɛ̃t", None  # vingt-deux = /vɛ̃tdø/ (not quatre-vingt-deux)
                else:
                    m, ipa, cand = fr_word(lw, prev_word, elided)
                # liaison inside hyphenated forms: vient-il, est-elle, dit-on, a-t-il
                if ri + 1 < len(runs) and low[b:b + 1] == "-" and runs[ri + 1][2] in ("il", "ils", "elle", "elles", "on", "en", "y") \
                        and cand is not None and lw[cand] in "tdsxz" and m[cand] == "s":
                    m = list(m); m[cand] = "l"; ipa += "‿" + LIAISON_SOUND[lw[cand]]
                cand_pos = (a + cand) if (cand is not None and ri == len(runs) - 1) else None
            elif lang == "en":
                m, ipa = en_word(lw)
            elif lang == "es":
                m, ipa = es_word(lw)
            else:
                m, ipa = it_word(lw)
            if lang == "en" and len(runs) > 1:  # contractions: CMU knows "don't"
                pass
            for k, kind in enumerate(m):
                kinds[a + k] = kind
            if ipa:
                ipas.append(ipa)
            prev_word = lw if not elided else prev_word
        if lang == "fr" and runs:
            last = runs[-1][2]
            prev_word = ("qu'" + last) if low.startswith("qu") and len(runs) > 1 and last in ("ils", "elles") else last
        if lang == "en" and len(runs) > 1:
            pr = _cmu().get(low.replace("’", "'"))
            if pr:
                ipas = [_arpa_ipa(pr[0])]
        res.append({"s": None, "kinds": kinds, "tok": tok, "ipa": " ".join(ipas), "link": False})
        cands.append(cand_pos)
    # liaisons (French)
    if lang == "fr":
        for ti in range(len(toks) - 1):
            cp = cands[ti]
            tok = toks[ti]
            if cp is None or re.search(r"[,.;:!?…]$", tok.strip()):
                continue
            low = tok.lower()
            runs = _split_token(low)
            last = runs[-1][2] if runs else ""
            key = last if len(runs) == 1 else ("c'est" if low.replace("’", "'") == "c'est" else last)
            if key == "et" or key not in FR_LIAISON:
                continue
            if not _starts_vowel_fr(toks[ti + 1]):
                continue
            r = res[ti]
            ch = low[cp]
            if r["kinds"][cp] == "s":
                r["kinds"][cp] = "l"
            r["link"] = True
            r["ipa"] += "‿" + LIAISON_SOUND.get(ch, ch)
    for r in res:
        r["s"] = _spans(r.pop("tok"), r.pop("kinds"))
        r["sil"] = "".join(t for t, k in r["s"] if k == "s")
        r["mk"] = "".join(t for t, k in r["s"] if k == "m")
    return res


def analyze_lines(lines, lang):
    return [analyze_line(ws, lang) for ws in lines]
