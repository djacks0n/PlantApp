from datetime import datetime

GPS_IFD = 0x8825
EXIF_IFD = 0x8769
DATE_TAKEN = 0x9003
DATE_MODIFIED = 0x0132


def _to_degrees(value):
    degrees, minutes, seconds = (float(x) for x in value)
    return degrees + minutes / 60 + seconds / 3600


def get_gps(image):
    """Returns (lat, lon) from the photo's EXIF data, or None if it has no location."""
    try:
        gps = image.getexif().get_ifd(GPS_IFD)
        lat = _to_degrees(gps[2])
        lon = _to_degrees(gps[4])
        if gps.get(1) == "S":
            lat = -lat
        if gps.get(3) == "W":
            lon = -lon
        if lat == 0 and lon == 0:
            return None
        return lat, lon
    except Exception:
        return None


def get_date_taken(image):
    """Returns when the photo was taken as an ISO string, or None."""
    try:
        exif = image.getexif()
        raw = exif.get_ifd(EXIF_IFD).get(DATE_TAKEN) or exif.get(DATE_MODIFIED)
        return datetime.strptime(raw, "%Y:%m:%d %H:%M:%S").isoformat()
    except Exception:
        return None
