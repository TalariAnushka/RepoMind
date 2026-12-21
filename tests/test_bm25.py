from repomind.bm25 import BM25Index, tokenize


def test_tokenize_keeps_identifier_and_its_parts():
    tokens = tokenize("def validate_refresh_token(token):")
    assert "validate_refresh_token" in tokens      # exact identifier
    assert {"validate", "refresh", "token"} <= set(tokens)


def test_tokenize_splits_camel_case():
    tokens = tokenize("class RefreshTokenStore:")
    assert "refreshtokenstore" in tokens
    assert {"refresh", "token", "store"} <= set(tokens)


def test_exact_identifier_ranks_first():
    index = BM25Index([
        "def login(user): check the password and start a session",
        "def validate_refresh_token(token): raise TokenExpired if expired",
        "def refresh_page(): reload the dashboard for the user",
    ])
    hits = index.search("validate_refresh_token", k=3)
    assert hits[0][0] == 1


def test_plain_english_matches_identifier_parts():
    index = BM25Index([
        "def hash_password(password): return bcrypt.hashpw(password)",
        "def validate_refresh_token(token): check expiry",
    ])
    hits = index.search("how are refresh tokens validated?", k=2)
    assert hits and hits[0][0] == 1


def test_rare_term_beats_common_term():
    index = BM25Index([
        "the user can login and the user can logout",
        "the zebra handler processes the request",
        "the user profile page shows the user name",
    ])
    hits = index.search("zebra user", k=3)
    assert hits[0][0] == 1  # rare "zebra" outweighs common "user"


def test_no_keyword_overlap_returns_nothing():
    index = BM25Index(["def login(user): pass"])
    assert index.search("quantum entanglement", k=5) == []


def test_empty_index_and_zero_k():
    assert BM25Index([]).search("anything", k=5) == []
    assert BM25Index(["hello world"]).search("hello", k=0) == []
