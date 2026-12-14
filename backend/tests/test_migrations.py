"""Migrations build the schema from nothing, tear it down cleanly, and match the models exactly."""

import uuid

import pytest
from alembic import command
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url

from tests.conftest import TEST_DATABASE_URL, alembic_config


@pytest.fixture
def scratch_db_url():
    """A throwaway database, so this test can't disturb the shared test schema."""
    base = make_url(TEST_DATABASE_URL)
    name = f"studypal_mig_{uuid.uuid4().hex[:8]}"
    admin = create_engine(base.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{name}"'))
    try:
        yield base.set(database=name).render_as_string(hide_password=False)
    finally:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


def test_upgrade_downgrade_upgrade_and_no_drift(scratch_db_url):
    cfg = alembic_config(scratch_db_url)
    command.upgrade(cfg, "head")
    command.check(cfg)  # raises if the models and the migrations disagree

    command.downgrade(cfg, "base")
    engine = create_engine(scratch_db_url)
    try:
        assert set(inspect(engine).get_table_names()) == {"alembic_version"}
        command.upgrade(cfg, "head")
        tables = set(inspect(engine).get_table_names())
    finally:
        engine.dispose()
    assert {
        "users",
        "documents",
        "chunks",
        "ingestion_jobs",
        "conversations",
        "conversation_documents",
        "messages",
    } <= tables
