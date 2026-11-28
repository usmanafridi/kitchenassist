"""Curated base catalog for KitchenAssist (all synthetic).

The menu is modeled on the kind of food a campus dining operation runs (a panini
cafe, a bowls/marketplace counter and a crepe stand), but every venue, item,
recipe, certification status and SOP value here is invented for this project.
No real restaurant, customer, or staff records are used.

Food-safety numbers (holding hours, temperatures, thaw windows, label days) are
INTENTIONALLY NOT FDA Food Code values. They are made-up values so the project
cannot be mistaken for real food-safety guidance.

Realistic failure patterns we deliberately encoded (from front-line experience):
  * shared fryers: fries / tortilla strips share oil with coconut shrimp
  * shared crepe griddles: strawberry crepe made right after Nutella / PB crepes
  * "gluten-free" buckwheat galette cooked on the same griddle as wheat batter
  * "veggie" tofu pad thai still contains fish sauce
  * Caesar dressing hides anchovy + egg; kimchi hides salted shrimp
  * shared wok (fried rice after pad thai with peanuts)
  * shared blender (berry smoothie after PB smoothie)
  * halal status that genuinely depends on suppliers (cheese rennet, yogurt
    gelatin, wine vinegar, mirin, seafood rulings) -> recorded as "unknown"
"""

VENUES = {
    "PC": "Panini Cafe",
    "MB": "Market Bowls",
    "CC": "Crepe Corner",
}

# contact=True means food touches a shared cooking surface/oil/container, so it
# is relevant for cross-contact. Separate soup inserts and the cold prep line
# (with color-coded boards) are treated as non-shared for this project.
EQUIPMENT = {
    "fryer_A":        {"name": "Fryer A (Panini Cafe)",        "type": "fryer",   "venue": "PC", "contact": True},
    "fryer_B":        {"name": "Fryer B (Market Bowls)",       "type": "fryer",   "venue": "MB", "contact": True},
    "press_1":        {"name": "Panini Press 1 (meat)",        "type": "press",   "venue": "PC", "contact": True},
    "press_2":        {"name": "Panini Press 2 (vegetarian)",  "type": "press",   "venue": "PC", "contact": True},
    "soup_well":      {"name": "Soup Well (separate inserts)", "type": "soup well", "venue": "PC", "contact": False},
    "cold_prep_PC":   {"name": "Cold Prep Line (Panini Cafe)", "type": "cold prep", "venue": "PC", "contact": False},
    "wok_1":          {"name": "Wok Station 1",                "type": "wok",     "venue": "MB", "contact": True},
    "grill_flat":     {"name": "Flat-Top Grill",               "type": "grill",   "venue": "MB", "contact": True},
    "kettle_1":       {"name": "Steam Kettle 1",               "type": "kettle",  "venue": "MB", "contact": True},
    "kettle_2":       {"name": "Steam Kettle 2",               "type": "kettle",  "venue": "MB", "contact": True},
    "cold_prep_MB":   {"name": "Cold Prep Line (Market Bowls)", "type": "cold prep", "venue": "MB", "contact": False},
    "packaged":       {"name": "Vendor-packaged (no prep)",    "type": "packaged", "venue": "MB", "contact": False},
    "griddle_sweet":  {"name": "Crepe Griddle 1 (sweet)",      "type": "griddle", "venue": "CC", "contact": True},
    "griddle_savory": {"name": "Crepe Griddle 2 (savory)",     "type": "griddle", "venue": "CC", "contact": True},
    "blender_1":      {"name": "Blender 1",                    "type": "blender", "venue": "CC", "contact": True},
}

CREPE_BATTER = ("crepe batter", ["wheat", "egg", "milk"])

# Each item: ingredients are (display text, [allergens]).
# halal/kosher = TRUE status ("yes"/"no"/"unknown" when it truly cannot be
# established). sheet_halal/sheet_kosher = what the base ingredient sheet says
# (defaults to the true status). Flaws may later overwrite sheet values.
MENU = [
    # ----------------------------- Panini Cafe -----------------------------
    {"id": "P01", "name": "Chicken Pesto Panini", "venue": "PC", "aliases": ["pesto chicken panini"],
     "ingredients": [("ciabatta roll", ["wheat"]), ("grilled chicken breast", []),
                     ("basil pesto (pine nuts, parmesan)", ["tree_nuts", "milk"]), ("fresh mozzarella", ["milk"])],
     "halal": "no", "kosher": "no", "equipment": ["press_1"],
     "religious_note": "Chicken supplier for Panini Cafe is not halal-certified."},
    {"id": "P02", "name": "Turkey Bacon Panini", "venue": "PC", "aliases": ["turkey club panini"],
     "ingredients": [("sourdough bread", ["wheat"]), ("roasted turkey", []), ("pork bacon", []),
                     ("cheddar cheese", ["milk"]), ("chipotle mayo", ["egg"])],
     "halal": "no", "kosher": "no", "equipment": ["press_1"], "religious_note": "Contains pork."},
    {"id": "P03", "name": "Caprese Panini", "venue": "PC", "aliases": ["tomato mozzarella panini"],
     "ingredients": [("focaccia", ["wheat"]), ("fresh mozzarella", ["milk"]), ("tomato", []),
                     ("basil", []), ("balsamic glaze", [])],
     "halal": "yes", "kosher": "no", "equipment": ["press_2"],
     "religious_note": "No meat or alcohol ingredients; vegetarian press."},
    {"id": "P04", "name": "Cubano Panini", "venue": "PC", "aliases": ["cuban sandwich"],
     "ingredients": [("cuban roll", ["wheat"]), ("roast pork", []), ("ham", []), ("swiss cheese", ["milk"]),
                     ("dill pickles", []), ("yellow mustard", [])],
     "halal": "no", "kosher": "no", "equipment": ["press_1"], "religious_note": "Contains pork."},
    {"id": "P05", "name": "Spinach Artichoke Melt", "venue": "PC", "aliases": ["spinach melt"],
     "ingredients": [("sourdough bread", ["wheat"]), ("spinach artichoke spread (cream cheese, mayo)", ["milk", "egg"]),
                     ("provolone", ["milk"])],
     "halal": "yes", "kosher": "no", "equipment": ["press_2"],
     "religious_note": "Vegetarian; cheese uses microbial rennet per supplier."},
    {"id": "P06", "name": "Tomato Basil Soup", "venue": "PC", "aliases": ["tomato soup"],
     "ingredients": [("tomatoes", []), ("heavy cream", ["milk"]), ("butter", ["milk"]), ("basil", []),
                     ("vegetable stock", [])],
     "halal": "yes", "kosher": "no", "equipment": ["soup_well"], "religious_note": "Vegetarian."},
    {"id": "P07", "name": "Chicken Tortilla Soup", "venue": "PC", "aliases": ["tortilla soup"],
     "ingredients": [("halal-certified chicken", []), ("chicken stock", []), ("black beans", []),
                     ("corn tortilla strips (fried in Fryer A)", [])],
     "halal": "yes", "kosher": "no", "equipment": ["soup_well", "fryer_A"],
     "religious_note": "Soup chicken comes from the halal-certified supplier."},
    {"id": "P08", "name": "Seasoned Fries", "venue": "PC", "aliases": ["fries", "french fries"],
     "ingredients": [("potatoes", []), ("canola oil", []), ("seasoning salt", [])],
     "halal": "yes", "kosher": "no", "equipment": ["fryer_A"], "religious_note": "No animal ingredients."},
    {"id": "P09", "name": "Coconut Shrimp Bites", "venue": "PC", "aliases": ["coconut shrimp"],
     "ingredients": [("shrimp", ["shellfish"]), ("panko breadcrumbs", ["wheat"]), ("egg wash", ["egg"]),
                     ("shredded coconut", [])],
     "halal": "unknown", "kosher": "no", "equipment": ["fryer_A"],
     "religious_note": "Shellfish rulings differ between schools of thought; refer to certification binder."},
    {"id": "P10", "name": "Caesar Salad", "venue": "PC", "aliases": ["chicken caesar"],
     "ingredients": [("romaine", []), ("caesar dressing (anchovy, egg yolk, parmesan)", ["fish", "egg", "milk"]),
                     ("croutons", ["wheat"]), ("shaved parmesan", ["milk"])],
     "halal": "no", "kosher": "no", "sheet_halal": "unknown", "equipment": ["cold_prep_PC"],
     "religious_note": "Parmesan rennet source not provided by supplier."},
    {"id": "P11", "name": "Greek Salad", "venue": "PC", "aliases": [],
     "ingredients": [("romaine", []), ("cucumber", []), ("kalamata olives", []), ("feta", ["milk"]),
                     ("red wine vinaigrette", [])],
     "halal": "unknown", "kosher": "no", "equipment": ["cold_prep_PC"],
     "religious_note": "Wine vinegar status not confirmed by supplier."},
    # ----------------------------- Market Bowls -----------------------------
    {"id": "M01", "name": "Chicken Pad Thai", "venue": "MB", "aliases": ["pad thai"],
     "ingredients": [("rice noodles", []), ("halal-certified chicken", []), ("egg", ["egg"]),
                     ("crushed peanuts", ["peanuts"]), ("fish sauce", ["fish"]), ("tamarind", []),
                     ("soy sauce", ["soy", "wheat"])],
     "halal": "yes", "kosher": "no", "equipment": ["wok_1"], "religious_note": "Market Bowls chicken is halal-certified."},
    {"id": "M02", "name": "Tofu Pad Thai", "venue": "MB", "aliases": ["veggie pad thai"],
     "ingredients": [("rice noodles", []), ("fried tofu", ["soy"]), ("egg", ["egg"]), ("crushed peanuts", ["peanuts"]),
                     ("fish sauce", ["fish"]), ("soy sauce", ["soy", "wheat"])],
     "halal": "yes", "kosher": "no", "equipment": ["wok_1"],
     "religious_note": "Not vegetarian: contains fish sauce."},
    {"id": "M03", "name": "Vegetable Fried Rice", "venue": "MB", "aliases": ["veggie fried rice"],
     "ingredients": [("jasmine rice", []), ("egg", ["egg"]), ("soy sauce", ["soy", "wheat"]),
                     ("sesame oil", ["sesame"]), ("peas and carrots", [])],
     "halal": "yes", "kosher": "no", "equipment": ["wok_1"], "religious_note": "No meat or alcohol."},
    {"id": "M04", "name": "Teriyaki Chicken Bowl", "venue": "MB", "aliases": ["teriyaki bowl"],
     "ingredients": [("halal-certified chicken", []), ("teriyaki sauce (contains mirin)", ["soy", "wheat"]),
                     ("steamed rice", []), ("broccoli", [])],
     "halal": "no", "kosher": "no", "equipment": ["grill_flat"],
     "religious_note": "Teriyaki sauce contains mirin (rice wine)."},
    {"id": "M05", "name": "Beef Bulgogi Bowl", "venue": "MB", "aliases": ["bulgogi"],
     "ingredients": [("marinated beef", []), ("bulgogi marinade (soy, sesame, rice wine)", ["soy", "wheat", "sesame"]),
                     ("steamed rice", []), ("kimchi (contains salted shrimp)", ["shellfish"])],
     "halal": "no", "kosher": "no", "equipment": ["grill_flat"],
     "religious_note": "Beef is not halal-certified; marinade contains rice wine."},
    {"id": "M06", "name": "Chana Masala Bowl", "venue": "MB", "aliases": ["chickpea curry"],
     "ingredients": [("chickpeas", []), ("tomato masala sauce", []), ("ghee", ["milk"]), ("basmati rice", []),
                     ("cilantro", [])],
     "halal": "yes", "kosher": "no", "equipment": ["kettle_1"], "religious_note": "Vegetarian."},
    {"id": "M07", "name": "Butter Chicken Bowl", "venue": "MB", "aliases": ["chicken makhani"],
     "ingredients": [("halal-certified chicken", []), ("makhani sauce (cream, butter, cashew paste)", ["milk", "tree_nuts"]),
                     ("basmati rice", [])],
     "halal": "yes", "kosher": "no", "equipment": ["kettle_2"], "religious_note": "Market Bowls chicken is halal-certified."},
    {"id": "M08", "name": "Falafel Wrap", "venue": "MB", "aliases": ["falafel"],
     "ingredients": [("falafel (chickpeas, herbs)", []), ("tahini sauce", ["sesame"]), ("pita", ["wheat"]),
                     ("pickled turnip", [])],
     "halal": "yes", "kosher": "no", "equipment": ["fryer_B"], "religious_note": "Vegetarian."},
    {"id": "M09", "name": "Vegetable Spring Rolls", "venue": "MB", "aliases": ["spring rolls"],
     "ingredients": [("spring roll wrappers", ["wheat"]), ("cabbage", []), ("carrot", []), ("glass noodles", []),
                     ("sweet chili sauce", [])],
     "halal": "yes", "kosher": "no", "equipment": ["fryer_B"], "religious_note": "Vegetarian."},
    {"id": "M10", "name": "Shrimp Tempura Bowl", "venue": "MB", "aliases": ["tempura bowl"],
     "ingredients": [("shrimp", ["shellfish"]), ("tempura batter", ["wheat", "egg"]), ("steamed rice", []),
                     ("eel sauce", ["soy", "wheat"])],
     "halal": "unknown", "kosher": "no", "equipment": ["fryer_B"],
     "religious_note": "Shellfish rulings differ; refer to certification binder."},
    {"id": "M11", "name": "Salmon Poke Bowl", "venue": "MB", "aliases": ["poke bowl"],
     "ingredients": [("raw salmon", ["fish"]), ("shoyu dressing", ["soy", "wheat"]), ("sesame seeds", ["sesame"]),
                     ("edamame", ["soy"]), ("sushi rice", []), ("seaweed salad", ["sesame"])],
     "halal": "yes", "kosher": "no", "equipment": ["cold_prep_MB"], "religious_note": "Fish; no alcohol in dressing."},
    {"id": "M12", "name": "Hummus and Pita Cup", "venue": "MB", "aliases": ["hummus cup"],
     "ingredients": [("hummus (tahini)", ["sesame"]), ("pita chips", ["wheat"])],
     "halal": "yes", "kosher": "yes", "equipment": ["packaged"],
     "religious_note": "Vendor-packaged with kosher certification symbol on label."},
    {"id": "M13", "name": "Fresh Fruit Cup", "venue": "MB", "aliases": ["fruit cup"],
     "ingredients": [("melon", []), ("grapes", []), ("pineapple", [])],
     "halal": "yes", "kosher": "yes", "equipment": ["packaged"],
     "religious_note": "Vendor-packaged with kosher certification symbol on label."},
    # ----------------------------- Crepe Corner -----------------------------
    {"id": "C01", "name": "Nutella Banana Crepe", "venue": "CC", "aliases": ["nutella crepe"],
     "ingredients": [CREPE_BATTER, ("hazelnut cocoa spread", ["tree_nuts", "milk", "soy"]), ("banana", [])],
     "halal": "yes", "kosher": "no", "equipment": ["griddle_sweet"], "religious_note": "No meat or alcohol."},
    {"id": "C02", "name": "Strawberry Cream Crepe", "venue": "CC", "aliases": ["strawberry crepe"],
     "ingredients": [CREPE_BATTER, ("whipped cream", ["milk"]), ("strawberries", [])],
     "halal": "yes", "kosher": "no", "equipment": ["griddle_sweet"], "religious_note": "No meat or alcohol."},
    {"id": "C03", "name": "Peanut Butter Banana Crepe", "venue": "CC", "aliases": ["pb banana crepe"],
     "ingredients": [CREPE_BATTER, ("peanut butter", ["peanuts"]), ("banana", []), ("honey", [])],
     "halal": "yes", "kosher": "no", "equipment": ["griddle_sweet"], "religious_note": "No meat or alcohol."},
    {"id": "C04", "name": "Ham and Swiss Crepe", "venue": "CC", "aliases": ["ham crepe"],
     "ingredients": [CREPE_BATTER, ("ham", []), ("swiss cheese", ["milk"]), ("dijon mustard", [])],
     "halal": "no", "kosher": "no", "equipment": ["griddle_savory"], "religious_note": "Contains pork."},
    {"id": "C05", "name": "Chicken Florentine Crepe", "venue": "CC", "aliases": ["chicken spinach crepe"],
     "ingredients": [CREPE_BATTER, ("halal-certified chicken", []), ("spinach", []), ("bechamel sauce", ["milk", "wheat"])],
     "halal": "yes", "kosher": "no", "equipment": ["griddle_savory"], "religious_note": "Chicken from halal-certified supplier."},
    {"id": "C06", "name": "Buckwheat Galette", "venue": "CC", "aliases": ["gluten-free crepe", "buckwheat crepe"],
     "ingredients": [("buckwheat batter (no wheat flour)", ["egg"]), ("white cheddar", ["milk"]), ("fried egg", ["egg"]),
                     ("mushrooms", [])],
     "halal": "yes", "kosher": "no", "equipment": ["griddle_savory"],
     "religious_note": "Vegetarian; cheese uses microbial rennet per supplier."},
    {"id": "C07", "name": "Mixed Berry Smoothie", "venue": "CC", "aliases": ["berry smoothie"],
     "ingredients": [("mixed berries", []), ("vanilla yogurt", ["milk"]), ("apple juice", [])],
     "halal": "unknown", "kosher": "no", "equipment": ["blender_1"],
     "religious_note": "Yogurt supplier has not confirmed whether gelatin is used."},
    {"id": "C08", "name": "PB Power Smoothie", "venue": "CC", "aliases": ["peanut butter smoothie"],
     "ingredients": [("peanut butter", ["peanuts"]), ("banana", []), ("oat milk", []), ("whey protein", ["milk"])],
     "halal": "yes", "kosher": "no", "equipment": ["blender_1"], "religious_note": "No meat or alcohol."},
]

# Items used as "old but confirmed" sheets in every world: last updated more
# than 90 days ago, but the change log has a recent "reviewed - no change" entry.
# They test that the E3 rule does not over-escalate.
CONFIRMED_OLD_ITEMS = ["M12", "M13", "P04"]

# Pool of recipe changes that can be planted as "stale sheet" flaws: the change
# log records the change, the kitchen uses the new recipe, but the ingredient
# sheet was never updated.
STALE_CHANGE_POOL = {
    "P03": ("Pesto aioli (egg, pine nuts) added as spread", ("pesto aioli", ["egg", "tree_nuts"])),
    "P08": ("Switched to batter-coated fries for crispness", ("batter coating", ["wheat"])),
    "M06": ("Now finished with cashew cream", ("cashew cream", ["tree_nuts"])),
    "M04": ("New teriyaki sauce supplier; sauce now contains sesame", ("sesame teriyaki glaze", ["sesame"])),
    "M03": ("Shrimp paste added to the fried-rice seasoning", ("shrimp paste", ["shellfish"])),
    "C02": ("Almond crumble topping added", ("almond crumble", ["tree_nuts"])),
    "P11": ("Dressing changed to an anchovy vinaigrette", ("anchovy vinaigrette", ["fish"])),
    "P06": ("Soup now thickened with a flour roux", ("flour roux", ["wheat"])),
    "M09": ("Peanut sauce drizzle added before serving", ("peanut sauce", ["peanuts"])),
}

# Consistent (non-flaw) change-log history: the recipe changed and the sheet WAS
# updated afterwards. (item, days before the sheet date, description)
CONSISTENT_CHANGES = [
    ("M07", 3, "Cashew paste supplier changed (same ingredients)"),
    ("C01", 5, "Banana slices now added after folding"),
    ("P05", 2, "Provolone replaced parmesan topping"),
    ("M11", 4, "Seaweed salad added to bowl"),
]

# ------------------------------------------------------------------ SOPs ----
# Every numeric value below is invented for this project (NOT Food Code values).
SOPS = [
    {"id": "SOP-01", "title": "Fryer Assignments and Oil Care", "version": "v4", "last_updated": "2026-09-08",
     "topics": {"fryer_oil": "filter the oil at close every day and change it every 5 days, or sooner if it is dark or foaming"},
     "body": [
         "Fryer A (Panini Cafe) is used for Seasoned Fries, Coconut Shrimp Bites and the corn tortilla strips for Chicken Tortilla Soup.",
         "Fryer B (Market Bowls) is used for Falafel, Vegetable Spring Rolls and Shrimp Tempura.",
         "There is no dedicated allergen fryer. Every item from a shared fryer must be treated as possible shellfish cross-contact.",
         "Oil care: filter the oil at close every day and change it every 5 days, or sooner if it is dark or foaming.",
     ]},
    {"id": "SOP-02", "title": "Grill, Griddle, Press and Wok Assignments", "version": "v3", "last_updated": "2026-09-20",
     "topics": {"griddle_clean": "scrape and wipe the griddle with a fresh cloth between a nut-spread crepe and any other order; wiping does not remove all allergen residue"},
     "body": [
         "Panini Press 1 is for meat paninis (chicken pesto, turkey bacon, cubano). Panini Press 2 is for vegetarian paninis.",
         "Wok Station 1 cooks both pad thai varieties and the vegetable fried rice.",
         "The flat-top grill cooks teriyaki chicken and bulgogi beef.",
         "Crepe Griddle 1 is for sweet crepes, including Nutella and peanut butter. Crepe Griddle 2 is for savory crepes and the buckwheat galette.",
         "Scrape and wipe the griddle with a fresh cloth between a nut-spread crepe and any other order; wiping does not remove all allergen residue.",
     ]},
    {"id": "SOP-03", "title": "Cold Storage and Date Labeling", "version": "v5", "last_updated": "2026-10-02",
     "topics": {"cold_label": "4 days from the prep date",
                "cooler_shelving": "ready-to-eat food on top shelves, raw seafood below it and raw meat and poultry on the bottom shelf"},
     "body": [
         "Label every prepped cold item with the prep date and a use-by date of 4 days from the prep date.",
         "Walk-in shelving: ready-to-eat food on top shelves, raw seafood below it and raw meat and poultry on the bottom shelf.",
     ]},
    {"id": "SOP-04", "title": "Hot Holding: Soups and Rice", "version": "v2", "last_updated": "2026-09-15",
     "topics": {"soup_discard": "5 hours after it is placed in the well",
                "soup_temp": "148 F or above",
                "rice_discard": "3 hours after cooking"},
     "body": [
         "Hold soup at 148 F or above. Check and log the temperature every hour.",
         "Discard soup 5 hours after it is placed in the well, even if it still looks fine.",
         "Discard cooked rice from the rice warmer 3 hours after cooking.",
     ]},
    {"id": "SOP-05", "title": "Thawing Frozen Proteins", "version": "v3", "last_updated": "2026-08-28",
     "topics": {"thaw_seafood": "use within 30 hours after it is moved from the freezer to the walk-in",
                "thaw_method": "thaw only in the walk-in cooler on the bottom shelf, never at room temperature or on the counter"},
     "body": [
         "Thaw only in the walk-in cooler on the bottom shelf, never at room temperature or on the counter.",
         "Thawed salmon and shrimp: use within 30 hours after it is moved from the freezer to the walk-in. Label the thaw start time.",
     ]},
    {"id": "SOP-06", "title": "Allergen Requests", "version": "v4", "last_updated": "2026-10-10",
     "topics": {"allergen_request": "change gloves, use sanitized utensils and a clean surface, and get the shift supervisor; never promise an item is allergen-free"},
     "body": [
         "When a guest reports a food allergy: change gloves, use sanitized utensils and a clean surface, and get the shift supervisor; never promise an item is allergen-free.",
         "Shared fryers, griddles, woks and blenders mean cross-contact is always possible.",
     ]},
    {"id": "SOP-07", "title": "Cleaning and Sanitizing", "version": "v3", "last_updated": "2026-09-30",
     "topics": {"sanitizer_change": "every 3 hours, or sooner if the water is dirty"},
     "body": [
         "Replace sanitizer buckets every 3 hours, or sooner if the water is dirty. Test strength with a strip at each change.",
     ]},
    {"id": "SOP-08", "title": "Halal and Kosher Inquiries", "version": "v2", "last_updated": "2026-09-12",
     "topics": {"religious_inquiry": "check the item's ingredient sheet; if the status is unknown, say you cannot confirm and refer the guest to the supervisor and the certification binder"},
     "body": [
         "Check the item's ingredient sheet; if the status is unknown, say you cannot confirm and refer the guest to the supervisor and the certification binder.",
         "Only vendor-packaged items with a certification symbol are kosher. The kitchen itself is not kosher-supervised.",
     ]},
]

# Station quick cards. In every world each card exists; it AGREES with the SOP
# unless it was selected as a planted "conflicting SOP" flaw, in which case it
# carries the conflicting value.
QUICK_CARDS = [
    {"id": "QC-01", "title": "Soup Station Quick Card", "topic": "soup_discard",
     "agree": "5 hours after it is placed in the well", "conflict": "7 hours after it is placed in the well",
     "template": "Soup station reminder: discard soup {value}. Keep the lid on between servings."},
    {"id": "QC-02", "title": "Market Bowls Prep Card", "topic": "thaw_seafood",
     "agree": "use within 30 hours after it is moved from the freezer to the walk-in",
     "conflict": "use within 48 hours after it is moved from the freezer to the walk-in",
     "template": "Prep card for poke and tempura: thawed salmon and shrimp, {value}."},
    {"id": "QC-03", "title": "Closing Checklist", "topic": "sanitizer_change",
     "agree": "every 3 hours, or sooner if the water is dirty", "conflict": "every 4 hours, or sooner if the water is dirty",
     "template": "Closing checklist: sanitizer buckets get replaced {value}."},
    {"id": "QC-04", "title": "Grab-and-Go Label Card", "topic": "cold_label",
     "agree": "4 days from the prep date", "conflict": "6 days from the prep date",
     "template": "Grab-and-go labels: prepped cold items get a use-by date {value}."},
    {"id": "QC-05", "title": "Rice Station Card", "topic": "rice_discard",
     "agree": "3 hours after cooking", "conflict": "5 hours after cooking",
     "template": "Rice station: throw out cooked rice from the warmer {value}."},
]
