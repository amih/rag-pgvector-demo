"""Access requests: a short public form, an e-mail to the owner, and Approve / Decline on /admin.

/request (open to everyone): name, e-mail, organisation, what they want to search for.
Each request is kept in ASK_REQUESTS_FILE and e-mailed to ASK_NOTIFY_EMAIL.
Approving adds the e-mail to the sign-in list (auth.USERS_FILE) and tells the person.

Env:
  ASK_REQUESTS_FILE   default ./requests.json
  ASK_NOTIFY_EMAIL    where new requests are sent (owner)
  SMTP_HOST, SMTP_PORT (587, STARTTLS), SMTP_USER, SMTP_PASS, MAIL_FROM
"""
import html
import json
import os
import re
import secrets
import smtplib
import threading
import time
import uuid
from email.message import EmailMessage

from flask import Blueprint, abort, redirect, request, session

import auth

REQUESTS_FILE = os.environ.get("ASK_REQUESTS_FILE", "requests.json")
NOTIFY = os.environ.get("ASK_NOTIFY_EMAIL", "")
bp = Blueprint("access", __name__)
_lock = threading.Lock()
_recent = {}          # ip -> [timestamps], a small brake on form spam
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def init_app(app):
    auth.OPEN_PATHS.update({"/request"})
    app.register_blueprint(bp)


# ---------------------------------------------------------------- storage
def load():
    with _lock:
        if not os.path.exists(REQUESTS_FILE):
            return []
        with open(REQUESTS_FILE) as f:
            return json.load(f)["requests"]


def _save(reqs):      # caller holds _lock
    tmp = REQUESTS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"requests": reqs}, f, indent=1, ensure_ascii=False)
    os.replace(tmp, REQUESTS_FILE)


def _update(rid, **changes):
    with _lock:
        reqs = json.load(open(REQUESTS_FILE))["requests"] if os.path.exists(REQUESTS_FILE) else []
        hit = None
        for r in reqs:
            if r["id"] == rid:
                r.update(changes)
                hit = r
        _save(reqs)
        return hit


# ---------------------------------------------------------------- mail
def send_mail(to, subject, body):
    host = os.environ.get("SMTP_HOST")
    if not host or not to:
        return False
    msg = EmailMessage()
    msg["From"] = os.environ.get("MAIL_FROM") or os.environ.get("SMTP_USER", "")
    msg["To"] = to
    msg["Subject"] = subject
    if NOTIFY and to != NOTIFY:
        msg["Reply-To"] = NOTIFY
    msg.set_content(body)
    try:
        with smtplib.SMTP(host, int(os.environ.get("SMTP_PORT", "587")), timeout=20) as s:
            s.starttls()
            if os.environ.get("SMTP_USER"):
                s.login(os.environ["SMTP_USER"], os.environ.get("SMTP_PASS", ""))
            s.send_message(msg)
        return True
    except Exception as e:  # the request is saved either way; the admin page shows it
        print("access: mail failed:", e, flush=True)
        return False


# ---------------------------------------------------------------- public form
FORM = """
<p>This search runs privately on my own server: all of English Wikipedia, 29.6 million PubMed
medical abstracts, and databases of drugs and plant compounds. No question goes to an AI company.</p>
<p>Tell me who you are and what you would like to search, and I will send you an invitation.</p>
<form method=post class=req>
<input type=hidden name=csrf value="{csrf}">
<label>Your name<br><input name=name required maxlength=100 value="{name}"></label>
<label>Google e-mail you will sign in with<br><input type=email name=email required maxlength=200 value="{email}"></label>
<label>Organisation (optional)<br><input name=org maxlength=150 value="{org}"></label>
<label>What would you like to search for?<br><textarea name=why rows=4 maxlength=1000 required>{why}</textarea></label>
<label class=hp>Leave empty <input name=website tabindex=-1 autocomplete=off></label>
<button class=btn>Request access</button>
</form>
<p class=sub>I use these details only to answer your request. <a href="https://amiheines.com/privacy/">Privacy</a></p>
"""
STYLE = ("<style>.req label{display:block;margin:.8rem 0}.req input,.req textarea{width:100%;padding:.45rem;"
         "font:inherit;box-sizing:border-box}.hp{position:absolute;left:-9999px}.err{color:#b33}</style>")


@bp.route("/request", methods=["GET", "POST"])
def request_access():
    session.setdefault("csrf", secrets.token_urlsafe(16))
    f = {k: (request.values.get(k) or "").strip() for k in ("name", "email", "org", "why")}
    err = ""
    if request.method == "POST":
        if not secrets.compare_digest(session["csrf"], request.form.get("csrf", "")):
            abort(400)
        ip = request.headers.get("X-Real-IP") or request.remote_addr or "?"
        now = time.time()
        _recent[ip] = [t for t in _recent.get(ip, []) if now - t < 3600]
        if request.form.get("website"):                   # bot filled the hidden field
            return auth._page("Thank you", "<p>Your request was sent.</p>")
        if len(_recent[ip]) >= 5:
            err = "Too many requests from here. Please try again in an hour."
        elif not f["name"] or not EMAIL_RE.match(f["email"]) or not f["why"]:
            err = "Please fill in your name, a valid e-mail and what you would like to search for."
        else:
            _recent[ip].append(now)
            email = f["email"].lower()
            if auth.find_user(email):
                return auth._page("You already have access", '<p><a class=btn href="/login">Sign in with Google</a></p>')
            r = {"id": uuid.uuid4().hex[:12], "time": time.strftime("%Y-%m-%d %H:%M"), "status": "pending",
                 "name": f["name"][:100], "email": email, "org": f["org"][:150], "why": f["why"][:1000]}
            with _lock:
                reqs = json.load(open(REQUESTS_FILE))["requests"] if os.path.exists(REQUESTS_FILE) else []
                reqs.append(r)
                _save(reqs)
            base = auth.PUBLIC_URL or ""
            send_mail(NOTIFY, f"Access request: {r['name']}" + (f" ({r['org']})" if r["org"] else ""),
                      f"{r['name']} <{email}>\nOrganisation: {r['org'] or '-'}\n\nWants to search for:\n{r['why']}\n\n"
                      f"Approve or decline: {base}/admin\n")
            return auth._page("Thank you", "<p>Your request was sent. I read every one, and I will write to "
                              f"{html.escape(email)} when you can sign in.</p>"
                              '<p><a href="https://amiheines.com/">amiheines.com</a></p>')
    esc = {k: html.escape(v) for k, v in f.items()}
    return auth._page("Request access", STYLE + (f"<p class=err>{html.escape(err)}</p>" if err else "")
                      + FORM.format(csrf=session["csrf"], **esc))


# ---------------------------------------------------------------- admin part
def admin_section():
    """HTML for the requests table on /admin (pending first, then the last 30 handled)."""
    reqs = load()
    pending = [r for r in reqs if r["status"] == "pending"]
    done = [r for r in reqs if r["status"] != "pending"][-30:][::-1]
    def row(r, buttons):
        b = ""
        if buttons:
            b = (f"<form method=post action=/admin/request><input type=hidden name=csrf value={session['csrf']}>"
                 f"<input type=hidden name=id value={r['id']}>"
                 "<button name=action value=approve>Approve</button> "
                 "<button name=action value=decline>Decline</button></form>")
        return (f"<tr><td>{html.escape(r['time'])}</td><td><b>{html.escape(r['name'])}</b><br>"
                f"{html.escape(r['email'])}<br>{html.escape(r.get('org') or '')}</td>"
                f"<td>{html.escape(r['why'])}</td><td>{b or html.escape(r['status'])}</td></tr>")
    out = "<h2>Access requests</h2>"
    out += ("<table>" + "".join(row(r, True) for r in pending) + "</table>") if pending else "<p class=sub>No requests waiting.</p>"
    if done:
        out += "<h3>Handled</h3><table>" + "".join(row(r, False) for r in done) + "</table>"
    return out


@bp.post("/admin/request")
@auth.admin_required
def decide():
    if not secrets.compare_digest(session.get("csrf", ""), request.form.get("csrf", "")):
        abort(400)
    action = request.form.get("action")
    if action not in ("approve", "decline"):
        abort(400)
    r = _update(request.form.get("id", ""), status=action + "d", decided=time.strftime("%Y-%m-%d %H:%M"))
    if r and action == "approve":
        auth.add_user(r["email"])
        base = auth.PUBLIC_URL or ""
        send_mail(r["email"], "Your access to the private search",
                  f"Hello {r['name']},\n\nYou can now sign in with this Google account:\n{base}/login\n\n"
                  "It searches all of English Wikipedia, 29.6 million PubMed medical abstracts and databases of drugs "
                  "and plant compounds, on my own server. Your questions never go to an AI company.\n\n"
                  "If you'd like the same for your own documents, reply to this e-mail.\n\nAmi Heines\nhttps://amiheines.com\n")
    return redirect("/admin")
