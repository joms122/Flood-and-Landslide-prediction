from flask import Flask, render_template, request, redirect, url_for, session, flash
from functools import wraps
import sqlite3
import hashlib
import os
import pickle
import base64
import requests
from datetime import datetime
import re
from typing import Optional, Tuple

# ── FloodGuard ML imports ──────────────────────────────────────────────────────
from training import prediction  # make sure training/prediction.py is present

app = Flask(__name__)
app.secret_key = 'floodguard_secret_key_change_in_production'

DATABASE = 'floodguard_users.db'

# ── Static data used across routes ────────────────────────────────────────────
SATELLITE_DATA = [
    {'name': 'Delhi',     'sel': 'selected'},
    {'name': 'Mumbai',    'sel': ''},
    {'name': 'Kolkata',   'sel': ''},
    {'name': 'Bangalore', 'sel': ''},
    {'name': 'Chennai',   'sel': ''},
]

MONTHS = [
    {'name': 'May',  'sel': ''},
    {'name': 'June', 'sel': ''},
    {'name': 'July', 'sel': 'selected'},
]

CITIES = [
    {'name': 'Delhi',       'sel': 'selected'},
    {'name': 'Mumbai',      'sel': ''},
    {'name': 'Kolkata',     'sel': ''},
    {'name': 'Bangalore',   'sel': ''},
    {'name': 'Chennai',     'sel': ''},
    {'name': 'New York',    'sel': ''},
    {'name': 'Los Angeles', 'sel': ''},
    {'name': 'London',      'sel': ''},
    {'name': 'Paris',       'sel': ''},
    {'name': 'Sydney',      'sel': ''},
    {'name': 'Beijing',     'sel': ''},
]

# Load ML model once at startup
model = pickle.load(open('model.pickle', 'rb'))


# ── Database helpers ───────────────────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create database tables and seed a default admin account."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            fullname    TEXT    NOT NULL,
            email       TEXT    NOT NULL UNIQUE,
            username    TEXT    NOT NULL UNIQUE,
            password    TEXT    NOT NULL,
            role        TEXT    NOT NULL DEFAULT 'user',
            created_at  TEXT    NOT NULL
        )
    ''')
    cur.execute('''
        CREATE TABLE IF NOT EXISTS user_profiles (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id      INTEGER NOT NULL UNIQUE,
            phone        TEXT,
            city         TEXT,
            state        TEXT,
            bio          TEXT,
            updated_at   TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    ''')
    cur.execute('''
        CREATE TABLE IF NOT EXISTS contact_messages (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            name         TEXT NOT NULL,
            email        TEXT NOT NULL,
            subject      TEXT NOT NULL,
            message      TEXT NOT NULL,
            created_at   TEXT NOT NULL
        )
    ''')
    conn.commit()

    # Seed a default admin if none exists
    cur.execute("SELECT id FROM users WHERE role='admin' LIMIT 1")
    if cur.fetchone() is None:
        admin_password = hash_password('admin123')   # change after first login
        cur.execute('''
            INSERT INTO users (fullname, email, username, password, role, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', ('Administrator', 'admin@floodguard.com', 'admin',
              admin_password, 'admin',
              datetime.now().strftime('%Y-%m-%d %H:%M')))
        conn.commit()
    conn.close()


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


# ── Input validation ───────────────────────────────────────────────────────────

_EMAIL_RE = re.compile(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
_USERNAME_RE = re.compile(r'^[a-zA-Z0-9_]{3,30}$')


def validate_email(email: str) -> bool:
    return bool(email and len(email) <= 255 and _EMAIL_RE.match(email))


def validate_username(username: str) -> bool:
    return bool(username and _USERNAME_RE.match(username))


def validate_account_fields(fullname: str, email: str, username: str) -> Optional[str]:
    """Returns an error message, or None if valid."""
    if not fullname or len(fullname) > 120:
        return 'Full name is required and must be at most 120 characters.'
    if not validate_email(email):
        return 'Please enter a valid email address.'
    if not validate_username(username):
        return 'Username must be 3–30 characters and use letters, numbers, or underscores only.'
    return None


def validate_profile_fields(
    phone: str, city: str, state: str, bio: str
) -> Tuple[Optional[str], Tuple[str, str, str, str]]:
    """
    Phone: optional; if set, digits only, max 10 digits.
    City/state/bio: length limits.
    Returns (error_message_or_None, normalized_tuple).
    """
    phone = (phone or '').strip()
    city = (city or '').strip()
    state = (state or '').strip()
    bio = (bio or '').strip()

    if phone:
        if not phone.isdigit():
            return 'Phone must contain only digits.', (phone, city, state, bio)
        if len(phone) > 10:
            return 'Phone number must be at most 10 digits.', (phone, city, state, bio)
    if len(city) > 100:
        return 'City must be at most 100 characters.', (phone, city, state, bio)
    if len(state) > 100:
        return 'State must be at most 100 characters.', (phone, city, state, bio)
    if len(bio) > 500:
        return 'Bio must be at most 500 characters.', (phone, city, state, bio)
    return None, (phone, city, state, bio)


def validate_city_query(city: str) -> Optional[str]:
    if not city:
        return 'Please select or enter a city name.'
    if len(city) > 100:
        return 'City name must be at most 100 characters.'
    return None


def validate_contact_fields(name: str, email: str, subject: str, message: str) -> Optional[str]:
    if not name or len(name) < 4 or len(name) > 120:
        return 'Please enter a valid name (4-120 characters).'
    if not validate_email(email):
        return 'Please enter a valid email address.'
    if not subject or len(subject) < 4 or len(subject) > 200:
        return 'Please enter a valid subject (4-200 characters).'
    if not message or len(message) < 10 or len(message) > 2000:
        return 'Please enter a message between 10 and 2000 characters.'
    return None


# ── Access-control decorators ──────────────────────────────────────────────────

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login to access this page.', 'warning')
            return redirect(url_for('login'))
        if session.get('role') != 'admin':
            flash('Access denied. Admins only.', 'error')
            return redirect(url_for('index'))
        return f(*args, **kwargs)
    return decorated


# ── Auth routes ────────────────────────────────────────────────────────────────

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('index'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        if not username or not password:
            flash('Please fill in all fields.', 'error')
            return render_template('login.html')

        if len(username) > 80 or len(password) > 128:
            flash('Invalid login credentials.', 'error')
            return render_template('login.html')

        conn = get_db()
        user = conn.execute(
            'SELECT * FROM users WHERE username = ?', (username,)
        ).fetchone()
        conn.close()

        if user and user['password'] == hash_password(password):
            session['user_id']  = user['id']
            session['username'] = user['username']
            session['fullname'] = user['fullname']
            session['role']     = user['role']
            flash(f'Welcome back, {user["fullname"]}!', 'success')
            if user['role'] == 'admin':
                return redirect(url_for('admin_dashboard'))
            return redirect(url_for('index'))
        else:
            flash('Invalid username or password.', 'error')

    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if 'user_id' in session:
        return redirect(url_for('index'))

    if request.method == 'POST':
        fullname         = request.form.get('fullname', '').strip()
        email            = request.form.get('email', '').strip()
        username         = request.form.get('username', '').strip()
        password         = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')

        if not all([fullname, email, username, password, confirm_password]):
            flash('Please fill in all fields.', 'error')
            return render_template('register.html')

        if password != confirm_password:
            flash('Passwords do not match.', 'error')
            return render_template('register.html')

        if len(password) < 6:
            flash('Password must be at least 6 characters long.', 'error')
            return render_template('register.html')

        if len(password) > 128:
            flash('Password must be at most 128 characters long.', 'error')
            return render_template('register.html')

        acc_err = validate_account_fields(fullname, email, username)
        if acc_err:
            flash(acc_err, 'error')
            return render_template('register.html')

        conn = get_db()
        existing = conn.execute(
            'SELECT id FROM users WHERE username = ? OR email = ?',
            (username, email)
        ).fetchone()

        if existing:
            flash('Username or email already registered.', 'error')
            conn.close()
            return render_template('register.html')

        conn.execute('''
            INSERT INTO users (fullname, email, username, password, role, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (fullname, email, username, hash_password(password), 'user',
              datetime.now().strftime('%Y-%m-%d %H:%M')))
        conn.commit()
        conn.close()

        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html')


@app.route('/logout')
@login_required
def logout():
    session.clear()
    flash('You have been logged out.', 'success')
    return redirect(url_for('login'))


# ── Admin routes ───────────────────────────────────────────────────────────────

@app.route('/admin')
@admin_required
def admin_dashboard():
    conn = get_db()
    users = conn.execute(
        '''
        SELECT
            u.id,
            u.fullname,
            u.username,
            u.email,
            u.role,
            u.created_at,
            p.phone,
            p.city,
            p.state,
            p.bio,
            p.updated_at AS profile_updated_at
        FROM users u
        LEFT JOIN user_profiles p ON p.user_id = u.id
        ORDER BY u.created_at DESC
        '''
    ).fetchall()
    messages = conn.execute(
        '''
        SELECT id, name, email, subject, message, created_at
        FROM contact_messages
        ORDER BY id DESC
        '''
    ).fetchall()
    conn.close()
    return render_template('admin_dashboard.html', users=users, messages=messages)


@app.route('/admin/users/create', methods=['POST'])
@admin_required
def admin_create_user():
    fullname = request.form.get('fullname', '').strip()
    email = request.form.get('email', '').strip()
    username = request.form.get('username', '').strip()
    password = request.form.get('password', '')
    role = request.form.get('role', 'user').strip().lower()

    if not all([fullname, email, username, password]):
        flash('All fields are required to create a user.', 'error')
        return redirect(url_for('admin_dashboard'))

    if len(password) < 6:
        flash('Password must be at least 6 characters long.', 'error')
        return redirect(url_for('admin_dashboard'))

    if len(password) > 128:
        flash('Password must be at most 128 characters long.', 'error')
        return redirect(url_for('admin_dashboard'))

    acc_err = validate_account_fields(fullname, email, username)
    if acc_err:
        flash(acc_err, 'error')
        return redirect(url_for('admin_dashboard'))

    if role not in ('admin', 'user'):
        flash('Invalid role selected.', 'error')
        return redirect(url_for('admin_dashboard'))

    conn = get_db()
    existing = conn.execute(
        'SELECT id FROM users WHERE username = ? OR email = ?',
        (username, email)
    ).fetchone()
    if existing:
        conn.close()
        flash('Username or email already exists.', 'error')
        return redirect(url_for('admin_dashboard'))

    conn.execute('''
        INSERT INTO users (fullname, email, username, password, role, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (fullname, email, username, hash_password(password), role,
          datetime.now().strftime('%Y-%m-%d %H:%M')))
    conn.commit()
    conn.close()
    flash('User created successfully.', 'success')
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/users/<int:user_id>/update', methods=['POST'])
@admin_required
def admin_update_user(user_id):
    fullname = request.form.get('fullname', '').strip()
    email = request.form.get('email', '').strip()
    username = request.form.get('username', '').strip()
    role = request.form.get('role', 'user').strip().lower()
    password = request.form.get('password', '')

    if not all([fullname, email, username]):
        flash('Full name, email, and username are required.', 'error')
        return redirect(url_for('admin_dashboard'))

    acc_err = validate_account_fields(fullname, email, username)
    if acc_err:
        flash(acc_err, 'error')
        return redirect(url_for('admin_dashboard'))

    if role not in ('admin', 'user'):
        flash('Invalid role selected.', 'error')
        return redirect(url_for('admin_dashboard'))

    conn = get_db()
    user = conn.execute('SELECT id FROM users WHERE id = ?', (user_id,)).fetchone()
    if user is None:
        conn.close()
        flash('User not found.', 'error')
        return redirect(url_for('admin_dashboard'))

    duplicate = conn.execute(
        'SELECT id FROM users WHERE (username = ? OR email = ?) AND id != ?',
        (username, email, user_id)
    ).fetchone()
    if duplicate:
        conn.close()
        flash('Username or email is already used by another account.', 'error')
        return redirect(url_for('admin_dashboard'))

    if password:
        if len(password) < 6:
            conn.close()
            flash('New password must be at least 6 characters long.', 'error')
            return redirect(url_for('admin_dashboard'))
        if len(password) > 128:
            conn.close()
            flash('New password must be at most 128 characters long.', 'error')
            return redirect(url_for('admin_dashboard'))
        conn.execute('''
            UPDATE users
            SET fullname = ?, email = ?, username = ?, role = ?, password = ?
            WHERE id = ?
        ''', (fullname, email, username, role, hash_password(password), user_id))
    else:
        conn.execute('''
            UPDATE users
            SET fullname = ?, email = ?, username = ?, role = ?
            WHERE id = ?
        ''', (fullname, email, username, role, user_id))

    conn.commit()
    conn.close()
    flash('User updated successfully.', 'success')
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/users/<int:user_id>/delete', methods=['POST'])
@admin_required
def admin_delete_user(user_id):
    if session.get('user_id') == user_id:
        flash('You cannot delete your own admin account while logged in.', 'error')
        return redirect(url_for('admin_dashboard'))

    conn = get_db()
    conn.execute('DELETE FROM user_profiles WHERE user_id = ?', (user_id,))
    deleted = conn.execute('DELETE FROM users WHERE id = ?', (user_id,))
    conn.commit()
    conn.close()

    if deleted.rowcount == 0:
        flash('User not found.', 'error')
    else:
        flash('User deleted successfully.', 'success')
    return redirect(url_for('admin_dashboard'))


@app.route('/profile')
@login_required
def profile():
    conn = get_db()
    user = conn.execute(
        'SELECT fullname, email, username FROM users WHERE id = ?',
        (session['user_id'],)
    ).fetchone()
    profile_data = conn.execute(
        'SELECT phone, city, state, bio, updated_at FROM user_profiles WHERE user_id = ?',
        (session['user_id'],)
    ).fetchone()
    conn.close()
    return render_template('profile.html', user=user, profile=profile_data)


@app.route('/profile/create', methods=['POST'])
@login_required
def create_profile():
    phone = request.form.get('phone', '').strip()
    city = request.form.get('city', '').strip()
    state = request.form.get('state', '').strip()
    bio = request.form.get('bio', '').strip()

    err, fields = validate_profile_fields(phone, city, state, bio)
    if err:
        flash(err, 'error')
        return redirect(url_for('profile'))
    phone, city, state, bio = fields

    conn = get_db()
    existing = conn.execute(
        'SELECT id FROM user_profiles WHERE user_id = ?',
        (session['user_id'],)
    ).fetchone()
    if existing:
        conn.close()
        flash('Profile already exists. Use update instead.', 'warning')
        return redirect(url_for('profile'))

    conn.execute(
        '''
        INSERT INTO user_profiles (user_id, phone, city, state, bio, updated_at)
        VALUES (?, ?, ?, ?, ?, ?)
        ''',
        (session['user_id'], phone, city, state, bio,
         datetime.now().strftime('%Y-%m-%d %H:%M'))
    )
    conn.commit()
    conn.close()
    flash('Profile created successfully.', 'success')
    return redirect(url_for('profile'))


@app.route('/profile/update', methods=['POST'])
@login_required
def update_profile():
    phone = request.form.get('phone', '').strip()
    city = request.form.get('city', '').strip()
    state = request.form.get('state', '').strip()
    bio = request.form.get('bio', '').strip()

    err, fields = validate_profile_fields(phone, city, state, bio)
    if err:
        flash(err, 'error')
        return redirect(url_for('profile'))
    phone, city, state, bio = fields

    conn = get_db()
    existing = conn.execute(
        'SELECT id FROM user_profiles WHERE user_id = ?',
        (session['user_id'],)
    ).fetchone()
    if existing:
        conn.execute(
            '''
            UPDATE user_profiles
            SET phone = ?, city = ?, state = ?, bio = ?, updated_at = ?
            WHERE user_id = ?
            ''',
            (phone, city, state, bio,
             datetime.now().strftime('%Y-%m-%d %H:%M'),
             session['user_id'])
        )
    else:
        conn.execute(
            '''
            INSERT INTO user_profiles (user_id, phone, city, state, bio, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ''',
            (session['user_id'], phone, city, state, bio,
             datetime.now().strftime('%Y-%m-%d %H:%M'))
        )
    conn.commit()
    conn.close()
    flash('Profile updated successfully.', 'success')
    return redirect(url_for('profile'))


@app.route('/profile/delete', methods=['POST'])
@login_required
def delete_profile():
    conn = get_db()
    deleted = conn.execute(
        'DELETE FROM user_profiles WHERE user_id = ?',
        (session['user_id'],)
    )
    conn.commit()
    conn.close()
    if deleted.rowcount == 0:
        flash('No profile details found to delete.', 'warning')
    else:
        flash('Profile details deleted successfully.', 'success')
    return redirect(url_for('profile'))


# ── FloodGuard routes (all protected by login) ─────────────────────────────────

@app.route('/')
@app.route('/index.html')
@login_required
def index():
    return render_template('index.html')


@app.route('/contact/submit', methods=['POST'])
@login_required
def submit_contact_message():
    name = request.form.get('name', '').strip()
    email = request.form.get('email', '').strip()
    subject = request.form.get('subject', '').strip()
    message = request.form.get('message', '').strip()

    validation_error = validate_contact_fields(name, email, subject, message)
    if validation_error:
        return validation_error, 400

    conn = get_db()
    conn.execute(
        '''
        INSERT INTO contact_messages (name, email, subject, message, created_at)
        VALUES (?, ?, ?, ?, ?)
        ''',
        (name, email, subject, message, datetime.now().strftime('%Y-%m-%d %H:%M'))
    )
    conn.commit()
    conn.close()
    return 'OK'


@app.route('/plots.html', methods=['GET', 'POST'])
@login_required
def plots():
    return render_template('plots.html')


@app.route('/heatmaps.html', methods=['GET', 'POST'])
@login_required
def heatmaps():
    return render_template('heatmaps.html')


@app.route('/chart.html')
@login_required
def chart():
    return render_template('chart.html')


# ── Satellite route ────────────────────────────────────────────────────────────

@app.route('/satellite.html', methods=['GET', 'POST'])
@login_required
def satellite():
    # Deep-copy the defaults so we don't mutate the module-level lists
    data   = [dict(d) for d in SATELLITE_DATA]
    months = [dict(m) for m in MONTHS]

    if request.method == 'POST':
        place = request.form.get('place', 'Delhi')
        date  = request.form.get('date', 'July')

        # Mark selections
        for item in data:
            item['sel'] = 'selected' if item['name'] == place else ''
        for item in months:
            item['sel'] = 'selected' if item['name'] == date else ''

        text = f'{place} in {date} 2026'
    else:
        place = 'Delhi'
        date  = 'July'
        text  = 'Delhi in July 2026'
        # Keep the default 'selected' already set in the copies above

    image_file = ''
    try:
        direc = f'satellite_images/{place}_{date}.png'
        with open(direc, 'rb') as image_f:
            image_file = base64.b64encode(image_f.read()).decode('utf-8')
    except FileNotFoundError:
        pass  # image_file stays '' — template handles a missing image gracefully

    return render_template('satellite.html',
                           data=data,
                           months=months,
                           text=text,
                           image_file=image_file)


# ── Predicts route ─────────────────────────────────────────────────────────────

@app.route('/predicts.html', methods=['GET', 'POST'])
@login_required
def predicts():
    cities = [dict(c) for c in CITIES]

    if request.method == 'POST':
        try:
            cityname = request.form.get('city', '').strip()

            city_err = validate_city_query(cityname)
            if city_err:
                return render_template(
                    'predicts.html',
                    cities=cities,
                    cityname=city_err,
                )

            # Mark the matching city as selected
            for item in cities:
                item['sel'] = 'selected' if item['name'] == cityname else ''

            # Geocode with OpenCage
            URL     = 'https://api.opencagedata.com/geocode/v1/json'
            api_key = 'ea7267a004eb40e0a7d488d4abfec2f8'
            r       = requests.get(URL, params={'q': cityname, 'key': api_key}, timeout=10)
            geo     = r.json()

            if not geo.get('results'):
                raise ValueError('No geocoding results found.')

            latitude  = geo['results'][0]['geometry']['lat']
            longitude = geo['results'][0]['geometry']['lng']

            # Fetch weather & run prediction
            final = prediction.get_data(latitude, longitude)
            final[4] *= 15

            pred = 'Safe' if str(model.predict([final])[0]) == '0' else 'Unsafe'

            return render_template(
                'predicts.html',
                cityname   = f'Information about {cityname}',
                cities     = cities,
                temp       = round(final[0], 2),
                maxt       = round(final[1], 2),
                wspd       = round(final[2], 2),
                cloudcover = round(final[3], 2),
                percip     = round(final[4], 2),
                humidity   = round(final[5], 2),
                pred       = pred,
            )

        except Exception as e:
            print(f'Prediction error: {e}')
            return render_template(
                'predicts.html',
                cities   = cities,
                cityname = "Oops, we weren't able to retrieve data for that city.",
            )

    # GET – show empty form
    return render_template('predicts.html',
                           cities   = cities,
                           cityname = 'Information about the city')


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    init_db()
    app.run(debug=True)
