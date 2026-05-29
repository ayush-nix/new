"""
Domain Dictionary for Sikkim Landslide Prediction NL2SQL system.
Maps abbreviations, scientific terms, and vague user language
to precise column/SQL context. All offline, deterministic.
"""

# ── Scientific abbreviations → full forms ──────────────────
ABBREVIATIONS = {
    # Vegetation / Remote Sensing
    "ndvi": "normalized difference vegetation index",
    "lulc": "land use land cover",
    # Soil / Moisture
    "ssm": "surface soil moisture",
    "sm": "soil moisture",
    "et": "evapotranspiration",
    "rh": "relative humidity",
    # Temperature
    "t2m": "temperature at 2 meters",
    # Seismic
    "pga": "peak ground acceleration",
    # Terrain
    "twi": "topographic wetness index",
    "spi": "stream power index",
    "dem": "digital elevation model",
    "asl": "above sea level",
    # Meteorological
    "dbz": "decibels relative to Z (radar reflectivity unit)",
    "mslp": "mean sea level pressure",
    "abl": "atmospheric boundary layer",
    "hpa": "hectopascal",
}

# ── Business/domain terms → SQL context hints for the LLM ────
BUSINESS_TERM_HINTS = {
    # ── Landslide prediction core ──
    # Thresholds match dashboard: LOW ≤55%, MODERATE 55-80%, HIGH ≥80%
    "dangerous": "Filter by landslide_probability >= 0.80 (HIGH Risk)",
    "unsafe": "Filter by landslide_probability >= 0.80 (HIGH Risk)",
    "critical": "Filter by landslide_probability >= 0.80 (HIGH Risk)",
    "risky": "Filter by landslide_probability > 0.55 (MODERATE or HIGH Risk)",
    "high risk": "Filter by landslide_probability >= 0.80",
    "elevated risk": "Filter by landslide_probability > 0.55",
    "moderate risk": "Filter by landslide_probability > 0.55 AND landslide_probability < 0.80",
    "medium risk": "Filter by landslide_probability > 0.55 AND landslide_probability < 0.80 (same as moderate)",
    "mid-level risk": "Filter by landslide_probability > 0.55 AND landslide_probability < 0.80 (same as moderate)",
    "low risk": "Filter by landslide_probability <= 0.55",
    "safe": "Filter by prediction = 0 AND landslide_probability <= 0.55",
    "no danger": "Filter by prediction = 0 AND landslide_probability <= 0.55 (same as safe/low risk)",
    "stable": "Filter by prediction = 0 across all dates for that location",
    "landslide": "Look at prediction, landslide_probability columns",
    "predicted": "Filter by prediction = 1",
    "not predicted": "Filter by prediction = 0",
    "flagged": "Filter by prediction = 1",
    "no-go": "Filter by prediction = 1 (unsafe zone)",
    "borderline": "Filter by landslide_probability BETWEEN 0.50 AND 0.60",
    "threshold": "The prediction threshold is 0.55 for landslide_probability",

    # ── Weather / Precipitation ──
    "cold": "Filter by Surface_Temperature_T2M < 0",
    "warm": "Filter by Surface_Temperature_T2M > 20",
    "hot": "Filter by Surface_Temperature_T2M > 30",
    "heavy rain": "Filter by Daily_Precipitation > 50 (IMD: >64.4mm = very heavy, >50mm = heavy)",
    "very heavy rain": "Filter by Daily_Precipitation > 64.4 (IMD standard for very heavy rainfall)",
    "light rain": "Filter by Daily_Precipitation BETWEEN 1 AND 10",
    "no rain": "Filter by Daily_Precipitation = 0",
    "zero precipitation": "Filter by Daily_Precipitation = 0",
    "very high precipitation": "Filter by Daily_Precipitation > 50 (mm, IMD heavy rainfall threshold)",
    "very low soil moisture": "Filter by Surface_Soil_Moisture < (SELECT AVG(Surface_Soil_Moisture) FROM prediction) — below average is very low",
    "humid": "Filter by Relative_Humidity > 80",
    "dry": "Filter by Daily_Precipitation = 0 AND Relative_Humidity < 40",
    "windy": "Filter by Daily_Wind_Speed > 10 OR Max_Gust > 15",
    "storm": "Filter by Daily_Wind_Speed > 15 AND Daily_Precipitation > 30",
    "foggy": "Filter by Mean_Fog_Cover > 50",
    "cloudy": "Filter by Total_Cloud_Cover > 70",
    "clear": "Filter by Total_Cloud_Cover < 20",
    "snowy": "Filter by Daily_Snow > 5",
    "southerly winds": "Filter by Mean_Wind_Direction BETWEEN 150 AND 250 (degrees)",

    # ── Terrain ──
    "steep": "slope is in RADIANS. 30 degrees = 0.5236 radians. Filter by slope > 0.5236",
    "very steep": "slope is in RADIANS. 45 degrees = 0.7854 radians. Filter by slope > 0.7854",
    "gentle": "slope is in RADIANS. 20 degrees = 0.3491 radians. Filter by slope < 0.3491",
    "flat": "slope is in RADIANS. 10 degrees = 0.1745 radians. Filter by slope < 0.1745",
    "high altitude": "Filter by elevation > 3000",
    "low altitude": "Filter by elevation < 1500",
    "north facing": "aspect is in RADIANS. North = aspect < 0.785 OR aspect > 5.498",
    "south facing": "aspect is in RADIANS. South = aspect BETWEEN 2.356 AND 3.927",
    "east facing": "aspect is in RADIANS. East = aspect BETWEEN 0.785 AND 2.356",
    "concave": "Filter by profilecurvature < 0 (concave slopes channel water)",
    "deforested": "Filter by NDVI < 0.2 (low vegetation)",
    "steepest jump": "NOT about slope! Means biggest increase: ORDER BY (col2 - col1) DESC LIMIT 1. Do NOT add slope filter.",
    "biggest jump": "NOT about slope! Means biggest increase: ORDER BY (col2 - col1) DESC LIMIT 1. Do NOT add slope filter.",
    "biggest increase": "ORDER BY (later_value - earlier_value) DESC LIMIT 1",
    "jump": "Means difference or increase: ORDER BY (col_b - col_a) DESC. NOT terrain slope.",

    # ── Soil / Moisture ──
    "saturated": "Filter by Surface_Soil_Moisture > 40 OR Root_Zone_Soil_Moisture > 80",
    "wet soil": "Filter by Surface_Soil_Moisture > 25",
    "dry soil": "Filter by Surface_Soil_Moisture < 10",

    # ── Seismic ──
    "earthquake": "Look at seismic_pga, seismic_count columns",
    "seismic": "Look at seismic_pga, seismic_count columns",
    "tremor": "Filter by seismic_pga > 0.01",
    "seismic event": "Filter by seismic_count > 0 OR seismic_pga > 0",
    "compound hazard": "Multiple hazards: e.g. seismic_pga > 0 AND Daily_Precipitation > 10",

    # ── Time / Date ──
    "christmas": "prediction_date = '2025-12-25'",
    "christmas 2025": "prediction_date = '2025-12-25'",
    "today": "Filter by prediction_date = DATE('now')",
    "this week": "Filter by prediction_date >= DATE('now', '-7 days')",
    "last week": "Filter by prediction_date BETWEEN DATE('now','-14 days') AND DATE('now','-7 days')",
    "recently": "ORDER BY prediction_date DESC LIMIT 20",
    "latest": "ORDER BY prediction_date DESC LIMIT 10",
    "consecutive days": "Use self-JOIN on location_id: JOIN prediction p2 ON p1.location_id = p2.location_id AND DATE(p1.prediction_date, '+1 day') = p2.prediction_date",
    "day by day": "GROUP BY prediction_date with AVG(landslide_probability), COUNT(*), SUM(CASE WHEN prediction=1 THEN 1 ELSE 0 END) as flagged_count ORDER BY prediction_date",
    "day-by-day": "GROUP BY prediction_date with AVG(landslide_probability), COUNT(*), SUM(CASE WHEN prediction=1 THEN 1 ELSE 0 END) as flagged_count ORDER BY prediction_date",
    "summary": "GROUP BY the key dimension (prediction_date for temporal, gd.key for geographic) with COUNT(*) and AVG(landslide_probability)",
    "risk summary": "GROUP BY prediction_date with COUNT(*), AVG(landslide_probability), SUM(CASE WHEN prediction=1 THEN 1 ELSE 0 END) as high_risk_count ORDER BY prediction_date",
    "weekday": "Use CASE WHEN CAST(strftime('%w', prediction_date) AS INTEGER) BETWEEN 1 AND 5 THEN 'weekday' ELSE 'weekend' END for grouping",
    "weekend": "Use CASE WHEN CAST(strftime('%w', prediction_date) AS INTEGER) IN (0, 6) THEN 'weekend' ELSE 'weekday' END for grouping",
    "weekday vs weekend": "GROUP BY CASE WHEN CAST(strftime('%w', prediction_date) AS INTEGER) BETWEEN 1 AND 5 THEN 'weekday' ELSE 'weekend' END with AVG(landslide_probability)",
    "most dangerous": "GROUP BY prediction_date, then COUNT(*) WHERE prediction = 1 or landslide_probability >= 0.80, ORDER BY count DESC LIMIT 1",
    "maximum number of": "GROUP BY the date/dimension, COUNT(*) with the filter, ORDER BY COUNT(*) DESC LIMIT 1",
    "simultaneously": "GROUP BY prediction_date HAVING COUNT(DISTINCT p.district_id) >= N — for all districts showing same condition on same date",
    "all four districts": "Sikkim has 6 districts (Gangtok, Namchi, Mangan, Gyalshing, Pakyong, Soreng). GROUP BY prediction_date HAVING COUNT(DISTINCT p.district_id) >= 4",
    "all districts": "GROUP BY prediction_date HAVING COUNT(DISTINCT p.district_id) = (SELECT COUNT(DISTINCT id) FROM geo_districts WHERE state_id = (SELECT id FROM geo_states WHERE key = 'sikkim'))",

    # ── Geography / Location (MULTI-TABLE JOINs) ──
    # CRITICAL: When user mentions a place name, JOIN the appropriate geo table.
    # geo_states.key, geo_districts.key, geo_tehsils.key store names in snake_case.
    # Convert user input: lowercase + replace spaces with underscores.
    "district": "JOIN geo_districts gd ON p.district_id = gd.id — use gd.key for district name",
    "state": "JOIN geo_states gs ON p.state_id = gs.id — use gs.key for state name",
    "tehsil": "JOIN geo_tehsils gt ON p.tehsil_id = gt.id — use gt.key for tehsil name",
    "location": "JOIN location_points lp ON p.location_id = lp.id for encrypted coordinates",
    "zone": "GROUP BY p.district_id with JOIN geo_districts for district-wise analysis",
    "area": "GROUP BY p.district_id with JOIN geo_districts gd ON p.district_id = gd.id, SELECT gd.key",
    "region": "GROUP BY p.state_id with JOIN geo_states gs ON p.state_id = gs.id, SELECT gs.key",
    "unique location": "Use DISTINCT p.location_id or GROUP BY p.location_id",
    "same location": "Match on p.location_id = p2.location_id (same grid point)",
    # Sikkim-specific place names
    "sikkim": "JOIN geo_states gs ON p.state_id = gs.id WHERE gs.key = 'sikkim'",
    "north sikkim": "JOIN geo_districts gd ON p.district_id = gd.id WHERE gd.key = 'mangan' — North Sikkim is the Mangan district",
    "south sikkim": "JOIN geo_districts gd ON p.district_id = gd.id WHERE gd.key = 'namchi' — South Sikkim is the Namchi district",
    "east sikkim": "JOIN geo_districts gd ON p.district_id = gd.id WHERE gd.key IN ('gangtok', 'pakyong') — East Sikkim covers Gangtok and Pakyong",
    "west sikkim": "JOIN geo_districts gd ON p.district_id = gd.id WHERE gd.key IN ('gyalshing', 'soreng') — West Sikkim covers Gyalshing and Soreng",
    "gangtok": "JOIN geo_districts gd ON p.district_id = gd.id WHERE gd.key = 'gangtok'",
    "namchi": "JOIN geo_districts gd ON p.district_id = gd.id WHERE gd.key = 'namchi'",
    "mangan": "JOIN geo_districts gd ON p.district_id = gd.id WHERE gd.key = 'mangan'",
    "gyalshing": "JOIN geo_districts gd ON p.district_id = gd.id WHERE gd.key = 'gyalshing'",
    "pakyong": "JOIN geo_districts gd ON p.district_id = gd.id WHERE gd.key = 'pakyong'",
    "soreng": "JOIN geo_districts gd ON p.district_id = gd.id WHERE gd.key = 'soreng'",
    "west bengal": "JOIN geo_states gs ON p.state_id = gs.id WHERE gs.key = 'west_bengal'",
    "himachal": "JOIN geo_states gs ON p.state_id = gs.id WHERE gs.key = 'himachal_pradesh'",
    "uttarakhand": "JOIN geo_states gs ON p.state_id = gs.id WHERE gs.key = 'uttarakhand'",
    "arunachal": "JOIN geo_states gs ON p.state_id = gs.id WHERE gs.key = 'arunachal_pradesh'",

    # ── Aggregation patterns ──
    "average": "Use AVG() function",
    "total": "Use SUM() function",
    "count": "Use COUNT() function",
    "maximum": "Use MAX() function",
    "minimum": "Use MIN() function",
    "trend": "ORDER BY prediction_date ASC to see temporal changes",
    "variance": "Use (MAX(col) - MIN(col)) or AVG((col - mean)^2) for spread",
    "top 10%": "Use subquery: WHERE col > (SELECT col FROM prediction ORDER BY col DESC LIMIT 1 OFFSET (SELECT COUNT(*)/10 FROM prediction))",
    "median": "Use subquery: ORDER BY col LIMIT 1 OFFSET (SELECT COUNT(*)/2 FROM prediction)",
    "worst": "ORDER BY landslide_probability DESC LIMIT N",
    "best": "ORDER BY landslide_probability ASC LIMIT N",
    "persistent": "COUNT(prediction = 1) grouped by location across dates",

    # ── Comparison patterns ──
    "above average": "Use subquery: WHERE col > (SELECT AVG(col) FROM prediction)",
    "below average": "Use subquery: WHERE col < (SELECT AVG(col) FROM prediction)",
    "above normal": "Use subquery: WHERE col > (SELECT AVG(col) FROM prediction)",
    "unusual": "Compare against average using subquery",
    "anomaly": "Look for contradictory signals in data",
    "compare": "Use two subqueries or CASE WHEN for comparison",
    "rising": "Use self-JOIN to compare same location across consecutive dates",
    "increasing": "Use self-JOIN: t2.col > t1.col where t2 is next day",
    "flipped": "Use self-JOIN checking prediction changed between consecutive dates",
}

# ── Column group definitions ─────────────────────────────────
GROUP_KEYWORDS = {
    "Identity": ["id", "record", "entry", "grid", "point"],
    "Geography": ["location", "district", "state", "tehsil", "area", "zone", "region",
                  "place", "city", "town", "village", "lat", "lon", "coordinate",
                  "sikkim", "gangtok", "namchi", "mangan", "gyalshing", "pakyong",
                  "soreng", "nathula", "lachen", "chungthang", "rangpo", "ravangla",
                  "west bengal", "himachal", "uttarakhand", "arunachal",
                  "where", "which district", "which state", "which tehsil"],
    "Prediction": ["prediction", "landslide", "probability", "risk", "danger", "safe",
                   "forecast", "outcome", "flagged", "threat", "hazard", "no-go",
                   "borderline", "threshold", "stable"],
    "Temporal": ["date", "time", "day", "week", "when", "month", "year", "december",
                 "christmas", "consecutive", "trend", "daily", "weekday", "weekend"],
    "Terrain": ["terrain", "elevation", "slope", "aspect", "flow", "curvature", "stream",
                "wetness", "drainage", "lineament", "steep", "altitude", "gradient",
                "height", "concave", "north facing", "south facing", "east facing",
                "topographic", "accumulation"],
    "Geological": ["lithology", "geomorphology", "soil texture", "lulc", "land use", "rock",
                   "geology", "texture", "land cover", "bedrock", "deforested"],
    "Precipitation": ["rain", "precipitation", "rainfall", "cumulative", "humidity",
                      "temperature", "temp", "t2m", "humid", "moisture content"],
    "SoilMoisture": ["soil moisture", "surface soil", "root zone", "moisture",
                     "water content", "saturation", "subsurface", "water table",
                     "saturated"],
    "Evapotranspiration": ["evapotranspiration", "et", "evaporation", "transpiration",
                           "water loss", "moisture retention"],
    "Vegetation": ["ndvi", "vegetation", "greenness", "forest", "plant", "plant health",
                   "deforestation"],
    "Seismic": ["seismic", "earthquake", "pga", "tremor", "ground motion", "quake",
                "fault", "tectonic"],
    "Meteorological": ["wind", "pressure", "cloud", "gust", "visibility", "snow",
                       "lightning", "fog", "radar", "boundary layer", "weather",
                       "direction", "reflectivity", "southerly"],
    "Derived": ["interaction", "rainfall slope", "combined", "index", "trigger",
                "compound", "composite"],
}
