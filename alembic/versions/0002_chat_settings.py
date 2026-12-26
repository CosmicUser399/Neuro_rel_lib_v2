"""Add chat settings, selected documents, and collections.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-26
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add per-chat document settings and named collections."""

    op.create_table(
        "document_collections",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.add_column(
        "chats",
        sa.Column("description", sa.Text(), nullable=True),
    )
    op.add_column(
        "chats",
        sa.Column(
            "document_scope",
            sa.String(length=20),
            nullable=False,
            server_default="all",
        ),
    )
    op.add_column(
        "chats",
        sa.Column(
            "applied_collection_id",
            sa.String(length=36),
            nullable=True,
        ),
    )
    with op.batch_alter_table("chats") as batch_op:
        batch_op.create_foreign_key(
            "fk_chats_applied_collection_id",
            "document_collections",
            ["applied_collection_id"],
            ["id"],
            ondelete="SET NULL",
        )
    op.create_table(
        "document_collection_items",
        sa.Column(
            "collection_id",
            sa.String(length=36),
            nullable=False,
        ),
        sa.Column("standard_id", sa.String(length=36), nullable=False),
        sa.ForeignKeyConstraint(
            ["collection_id"],
            ["document_collections.id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["standard_id"],
            ["standards.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("collection_id", "standard_id"),
    )
    op.create_table(
        "chat_documents",
        sa.Column("chat_id", sa.String(length=36), nullable=False),
        sa.Column("standard_id", sa.String(length=36), nullable=False),
        sa.ForeignKeyConstraint(
            ["chat_id"],
            ["chats.id"],
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["standard_id"],
            ["standards.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("chat_id", "standard_id"),
    )


def downgrade() -> None:
    """Remove chat settings, selected documents, and collections."""

    op.drop_table("chat_documents")
    op.drop_table("document_collection_items")
    with op.batch_alter_table("chats") as batch_op:
        batch_op.drop_constraint(
            "fk_chats_applied_collection_id",
            type_="foreignkey",
        )
        batch_op.drop_column("applied_collection_id")
        batch_op.drop_column("document_scope")
        batch_op.drop_column("description")
    op.drop_table("document_collections")
