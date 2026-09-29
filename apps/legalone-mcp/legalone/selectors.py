"""
DOM selectors for Legal One web UI.

Tenant builds differ — override via LEGALONE_SEL_* env vars or edit defaults below.
TODO: Validate selectors against your tenant after first login.
"""

import os

# Login page
SEL_LOGIN_USERNAME = os.getenv(
    "LEGALONE_SEL_LOGIN_USER",
    "input[name='username'], input#username, input[type='email']",
)
SEL_LOGIN_PASSWORD = os.getenv(
    "LEGALONE_SEL_LOGIN_PASSWORD",
    "input[name='password'], input#password, input[type='password']",
)
SEL_LOGIN_SUBMIT = os.getenv(
    "LEGALONE_SEL_LOGIN_SUBMIT",
    "button[type='submit'], button:has-text('Sign in'), button:has-text('Entrar')",
)

# Logged-in shell (any match => likely authenticated)
SEL_LOGGED_IN_MARKERS = os.getenv(
    "LEGALONE_SEL_LOGGED_IN",
    "[data-testid='user-menu'], .user-profile, nav[aria-label='Main'], .app-header",
).split(",")

# Global search
SEL_SEARCH_INPUT = os.getenv(
    "LEGALONE_SEL_SEARCH",
    "input[type='search'], input[placeholder*='Search'], input[placeholder*='Pesquis']",
)
SEL_SEARCH_SUBMIT = os.getenv(
    "LEGALONE_SEL_SEARCH_SUBMIT",
    "button[type='submit'][aria-label*='Search'], button:has-text('Search'), button:has-text('Pesquisar')",
)
SEL_SEARCH_RESULTS = os.getenv(
    "LEGALONE_SEL_SEARCH_RESULTS",
    "[data-testid='search-results'] a, .search-results a, table tbody tr",
)

# Matter / case detail
SEL_MATTER_TITLE = os.getenv(
    "LEGALONE_SEL_MATTER_TITLE",
    "h1, [data-testid='matter-title'], .matter-header h1",
)
