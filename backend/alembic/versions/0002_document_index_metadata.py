"""Record which embedding model and chunking rules produced each document's chunks.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-14 23:08:19.634811

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("embedding_model", sa.String(length=200), nullable=True))
    op.add_column("documents", sa.Column("chunking_version", sa.String(length=50), nullable=True))
    op.add_column("documents", sa.Column("pages_without_text", sa.Integer(), nullable=True))
    op.create_check_constraint(
        op.f("ck_documents_pages_without_text_non_negative"),
        "documents",
        "pages_without_text IS NULL OR pages_without_text >= 0",
    )


def downgrade() -> None:
    op.drop_constraint(op.f("ck_documents_pages_without_text_non_negative"), "documents", type_="check")
    op.drop_column("documents", "pages_without_text")
    op.drop_column("documents", "chunking_version")
    op.drop_column("documents", "embedding_model")
