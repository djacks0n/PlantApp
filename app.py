import os
import uuid
import hashlib
import secrets
from datetime import datetime, timezone
from functools import wraps
from io import BytesIO

import folium
from dotenv import load_dotenv
from flask import Flask, render_template, request, redirect, url_for, session, flash
from PIL import Image
from supabase import create_client

from predictor import predict, using_real_model, CLASS_NAMES, COMMON_NAMES
from image_info import get_gps, get_date_taken

load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ["FLASK_SECRET_KEY"]
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024 #50 MB max

supabase = create_client(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
PEPPER = os.environ["PASSWORD_PEPPER"] #salt for every user
BUCKET = "observation-images"
MAP_CENTER = [38.85, -77.30] #Fairfax County


#password
def hash_password(password, salt):
    return hashlib.pbkdf2_hmac("sha256", (password + PEPPER).encode(), salt.encode(), 200_000).hex()


def login_required(view):
    @wraps(view)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in first.")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapper


def safe_next(target):
    if target and target.startswith("/") and not target.startswith("//"):
        return target
    return url_for("index")


#pages
@app.route("/")
def index():
    return render_template("index.html", real_model=using_real_model())


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not (3 <= len(username) <= 30):
            flash("Username must be 3-30 characters.")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.")
        elif supabase.table("app_users").select("id").eq("username", username).execute().data:
            flash("That username is taken.")
        else:
            salt = secrets.token_hex(16)
            user = supabase.table("app_users").insert({
                "username": username,
                "password_hash": hash_password(password, salt),
                "salt": salt,
            }).execute().data[0]
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            return redirect(safe_next(request.form.get("next")))

    return render_template("signup.html", next=request.args.get("next", ""))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        rows = supabase.table("app_users").select("*").eq("username", username).execute().data

        if rows and secrets.compare_digest(rows[0]["password_hash"], hash_password(password, rows[0]["salt"])):
            session["user_id"] = rows[0]["id"]
            session["username"] = rows[0]["username"]
            return redirect(safe_next(request.form.get("next")))
        flash("Wrong username or password.")

    return render_template("login.html", next=request.args.get("next", ""))


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


@app.route("/classify", methods=["POST"])
@login_required
def classify():
    files = [f for f in request.files.getlist("images") if f.filename]
    if not files:
        flash("Pick at least one image.")
        return redirect(url_for("index"))

    saved = 0
    missing_location = 0
    for file in files:
        data = file.read()
        try:
            image = Image.open(BytesIO(data))
            image.load()
        except Exception:
            flash(f"Couldn't read {file.filename}, skipped it.")
            continue

        gps = get_gps(image)
        location_source = "photo" if gps else None

        result = predict(image)

        extension = os.path.splitext(file.filename)[1].lower() or ".jpg"
        path = f"{session['user_id']}/{uuid.uuid4().hex}{extension}"
        supabase.storage.from_(BUCKET).upload(
            path=path, file=data, file_options={"content-type": file.mimetype or "image/jpeg"}
        )

        supabase.table("observations").insert({
            "user_id": session["user_id"],
            "filename": file.filename,
            "image_path": path,
            "image_url": supabase.storage.from_(BUCKET).get_public_url(path),
            "species": result["species"],
            "common_name": result["common_name"],
            "is_invasive": result["is_invasive"],
            "confidence": result["confidence"],
            "model_used": result["model_used"],
            "latitude": gps[0] if gps else None,
            "longitude": gps[1] if gps else None,
            "location_source": location_source,
            "observed_at": get_date_taken(image) or datetime.now(timezone.utc).isoformat(),
        }).execute()
        saved += 1
        if not gps:
            missing_location += 1

    flash(f"Classified {saved} image{'s' if saved != 1 else ''}.")
    if missing_location:
        return redirect(url_for("locate"))
    return redirect(url_for("observations"))


@app.route("/locate", methods=["GET", "POST"])
@login_required
def locate():
    if request.method == "POST":
        updated = 0
        for key, value in request.form.items():
            if not key.startswith("lat_") or not value:
                continue
            obs_id = key[4:]
            try:
                lat, lon = float(value), float(request.form[f"lon_{obs_id}"])
            except (KeyError, ValueError):
                continue
            supabase.table("observations").update({
                "latitude": lat, "longitude": lon, "location_source": "user",
            }).eq("id", obs_id).eq("user_id", session["user_id"]).execute()
            updated += 1
        flash(f"Saved {updated} location{'s' if updated != 1 else ''}.")
        return redirect(url_for("observations"))

    rows = (supabase.table("observations").select("*")
            .eq("user_id", session["user_id"]).is_("latitude", "null").execute().data)
    if not rows:
        return redirect(url_for("observations"))
    return render_template("locate.html", rows=rows, center=MAP_CENTER)


@app.route("/observations")
@login_required
def observations():
    species = request.args.get("species", "")
    start = request.args.get("start", "")
    end = request.args.get("end", "")

    query = supabase.table("observations").select("*").eq("user_id", session["user_id"])
    if species:
        query = query.eq("species", species)
    if start:
        query = query.gte("observed_at", start)
    if end:
        query = query.lte("observed_at", end + "T23:59:59")
    rows = query.order("observed_at", desc=True).execute().data

    return render_template(
        "observations.html", rows=rows, species=species, start=start, end=end,
        class_names=CLASS_NAMES, common_names=COMMON_NAMES,
    )


@app.route("/observations/<obs_id>/remove", methods=["POST"])
@login_required
def remove_observation(obs_id):
    rows = (supabase.table("observations").select("image_path")
            .eq("id", obs_id).eq("user_id", session["user_id"]).execute().data)
    if rows:
        supabase.storage.from_(BUCKET).remove([rows[0]["image_path"]])
        supabase.table("observations").delete().eq("id", obs_id).eq("user_id", session["user_id"]).execute()
        flash("Observation removed.")
    return redirect(request.referrer or url_for("observations"))


@app.route("/map")
def map_page():
    m = folium.Map(location=MAP_CENTER, zoom_start=10)
    count = 0
    only_mine = request.args.get("mine") == "1" and "user_id" in session

    query = supabase.table("observations").select("*")
    if only_mine:
        query = query.eq("user_id", session["user_id"])
    rows = supabase.table("observations").select('*, app_users!inner(username)').execute().data       
    
    for row in rows:
        username = row["app_users"]["username"]
        print(username)
        if row["latitude"] is None or row["longitude"] is None:
            continue
        popup = (
            f'<b>{row["common_name"]}</b><br><i>{row["species"]}</i><br>'
            f'{"Invasive" if row["is_invasive"] else "Native"} - {row["confidence"]:.0%}<br>'
            f'<b>Username</b>: {username}<br>'
            f'{row["observed_at"][:10]}<br><img src="{row["image_url"]}" width="150">'

        )
        folium.Marker(
            [row["latitude"], row["longitude"]],
            popup=folium.Popup(popup, max_width=200),
            tooltip=row["common_name"],
            icon=folium.Icon(color="red" if row["is_invasive"] else "green"),
        ).add_to(m)
        count += 1

    return render_template("map.html", map_html=m._repr_html_(), count=count, only_mine=only_mine)


@app.route("/profile")
@login_required
def profile():
    rows = supabase.table("observations").select("is_invasive").eq("user_id", session["user_id"]).execute().data
    user = supabase.table("app_users").select("username, created_at").eq("id", session["user_id"]).execute().data[0]
    return render_template(
        "profile.html", user=user, total=len(rows), invasive=sum(1 for r in rows if r["is_invasive"])
    )


@app.route("/settings")
@login_required
def settings():
    return render_template("settings.html")


@app.errorhandler(413)
def too_big(error):
    flash("That upload was too big (50 MB max at once). Try fewer images.")
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)
