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
    "dangerous": "Filter by landslide_probability > 0.7 OR prediction = 1",
    "risky": "Filter by landslide_probability > 0.5 OR prediction = 1",
    "high risk": "Filter by landslide_probability > 0.7 OR prediction = 1",
    "elevated risk": "Filter by landslide_probability > 0.5",
    "moderate risk": "Filter by landslide_probability BETWEEN 0.3 AND 0.7",
    "low risk": "Filter by landslide_probability < 0.3 AND prediction = 0",
    "safe": "Filter by prediction = 0 AND landslide_probability < 0.3",
    "stable": "Filter by prediction = 0 across all dates for that location",
    "landslide": "Look at prediction, landslide_probability columns",
    "predicted": "Filter by prediction = 1",
    "not predicted": "Filter by prediction = 0",
    "flagged": "Filter by prediction = 1",
    "no-go": "Filter by prediction = 1 (unsafe zone)",
    "borderline": "Filter by landslide_probability BETWEEN 0.25 AND 0.35 AND prediction = 0",
    "threshold": "The prediction threshold is around 0.55 for landslide_probability",

    # ── Weather / Precipitation ──
    "cold": "Filter by Surface_Temperature_T2M < 0",
    "warm": "Filter by Surface_Temperature_T2M > 20",
    "hot": "Filter by Surface_Temperature_T2M > 30",
    "heavy rain": "Filter by Daily_Precipitation > 50",
    "light rain": "Filter by Daily_Precipitation BETWEEN 1 AND 10",
    "no rain": "Filter by Daily_Precipitation = 0",
    "zero precipitation": "Filter by Daily_Precipitation = 0",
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
    "day by day": "ORDER BY prediction_date ASC",
    "weekday": "Use strftime('%w', prediction_date) BETWEEN '1' AND '5' for weekdays",
    "weekend": "Use strftime('%w', prediction_date) IN ('0', '6') for weekends",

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
