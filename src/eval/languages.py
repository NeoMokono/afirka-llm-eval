"""English names for language codes, used only inside prompts (e.g. 'Translate ... to Zulu').

Codes are the canonical ones used throughout this repo (they match the Masakhane datasets);
configs/benchmarks.yaml maps each to the dataset-specific code (e.g. orm -> gaz_Latn).
"""

NAMES = {
    "afr": "Afrikaans", "amh": "Amharic", "ary": "Moroccan Arabic", "arz": "Egyptian Arabic",
    "bam": "Bambara", "bem": "Bemba", "dik": "Southwestern Dinka", "eng": "English", "ewe": "Ewe",
    "fon": "Fon", "fra": "French", "fuv": "Nigerian Fulfulde", "hau": "Hausa", "ibo": "Igbo",
    "kab": "Kabyle", "kam": "Kamba", "kbp": "Kabiye", "kea": "Kabuverdianu", "kik": "Kikuyu",
    "kin": "Kinyarwanda", "kmb": "Kimbundu", "kon": "Kikongo", "lin": "Lingala",
    "lua": "Luba-Kasai", "lug": "Luganda", "luo": "Dholuo", "mos": "Mossi",
    "nso": "Northern Sotho", "nus": "Nuer", "nya": "Chichewa", "orm": "Oromo",
    "plt": "Plateau Malagasy", "run": "Kirundi", "sag": "Sango", "sna": "Shona", "som": "Somali",
    "sot": "Southern Sotho", "ssw": "Swati", "swa": "Swahili", "tir": "Tigrinya",
    "tsn": "Tswana", "tso": "Tsonga", "twi": "Twi", "umb": "Umbundu", "vai": "Vai",
    "wol": "Wolof", "xho": "Xhosa", "yor": "Yoruba", "zul": "Zulu",
}
