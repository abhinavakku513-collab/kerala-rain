"""Fixed choices. Changing one needs an entry in docs/DECISIONS.md."""

SEASON_MONTHS = (6, 7, 8, 9)
MAIN_LEAD = 2                          # rain from 08:30 IST tomorrow, for 24 hours
THRESHOLDS_MM = (64.5, 115.6, 204.5)   # IMD heavy, very heavy, extremely heavy
TARGET_MISS_RATE = 0.10
MIN_GATE_EPISODES = 10                 # maths needs 9; 10 matches our reporting rule
MIN_CELL_FRACTION = 0.25
SEED = 42

# Download box (south, north, west, east), padded for upwind features
BOX = (7.0, 20.0, 71.0, 79.0)

# Names exactly as in the DataMeet Census 2011 shapefile
KERALA = (
    "Alappuzha", "Ernakulam", "Idukki", "Kannur", "Kasaragod", "Kollam", "Kottayam",
    "Kozhikode", "Malappuram", "Palakkad", "Pathanamthitta", "Thiruvananthapuram",
    "Thrissur", "Wayanad",
)
HELPERS = {
    "Karnataka": ("Dakshina Kannada", "Udupi", "Uttara Kannada", "Kodagu", "Shimoga",
                  "Chikmagalur", "Hassan"),
    "Goa": ("North Goa", "South Goa"),
    "Maharashtra": ("Sindhudurg", "Ratnagiri", "Raigarh", "Kolhapur", "Satara"),
    "Tamil Nadu": ("The Nilgiris", "Kanniyakumari", "Coimbatore", "Theni", "Tirunelveli"),
}
