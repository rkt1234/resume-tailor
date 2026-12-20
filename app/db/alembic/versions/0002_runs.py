"""runs and run_artifacts tables

Revision ID: 0002_runs
Revises: 0001_resumes
Create Date: 2026-12-20
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0002_runs"
down_revision = "0001_resumes"
branch_labels = None
depends_on = None

run_status = postgresql.ENUM(
    "queued", "running", "awaiting_input", "completed", "failed", name="run_status"
)
artifact_kind = postgresql.ENUM("pdf", "tex", "report", name="artifact_kind")


def upgrade() -> None:
    op.create_table(
        "runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "resume_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("resumes.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("status", run_status, nullable=False),
        sa.Column("current_node", sa.String(64)),
        sa.Column("job_title", sa.String(300)),
        sa.Column("company", sa.String(300)),
        sa.Column("error", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_runs_resume_id", "runs", ["resume_id"])
    op.create_table(
        "run_artifacts",
        sa.Column(
            "run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("runs.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("kind", artifact_kind, primary_key=True),
        sa.Column("storage_key", sa.String(500), nullable=False),
        sa.Column("bytes", sa.Integer(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("run_artifacts")
    op.drop_index("ix_runs_resume_id", table_name="runs")
    op.drop_table("runs")
    artifact_kind.drop(op.get_bind(), checkfirst=True)
    run_status.drop(op.get_bind(), checkfirst=True)
