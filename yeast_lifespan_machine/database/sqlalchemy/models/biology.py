from datetime import date
from typing import Optional

from sqlalchemy import Float, ForeignKey, String, Text, Date
from sqlalchemy.orm import Mapped, mapped_column

from yeast_lifespan_machine.database.sqlalchemy.base import Base


class Strain(Base):
    __tablename__ = "ylm_strain"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(255), unique=True)
    genotype_string: Mapped[str] = mapped_column(Text, default="")
    notes: Mapped[str] = mapped_column(Text, default="{}")


class Mutation(Base):
    __tablename__ = "ylm_mutation"

    id: Mapped[int] = mapped_column(primary_key=True)
    gene: Mapped[str] = mapped_column(String(256))
    description: Mapped[str] = mapped_column(Text, default="")
    allele_type: Mapped[str] = mapped_column(String(256))


class StrainMutation(Base):
    __tablename__ = "ylm_strainmutation"

    id: Mapped[int] = mapped_column(primary_key=True)
    strain_id: Mapped[int] = mapped_column(ForeignKey("ylm_strain.id"))
    mutation_id: Mapped[int] = mapped_column(ForeignKey("ylm_mutation.id"))


class FluorescentMarker(Base):
    __tablename__ = "ylm_fluorescentmarker"

    id: Mapped[int] = mapped_column(primary_key=True)
    description: Mapped[str] = mapped_column(Text, default="")
    locus: Mapped[str] = mapped_column(String(256), default="")
    fluorescent_protein: Mapped[str] = mapped_column(String(256), default="")
    protein_tagged: Mapped[Optional[str]] = mapped_column(String(256), default="")
    # Django model has default=True (a bool) on a CharField — DB will store "True"
    structure_visualized: Mapped[str] = mapped_column(String(256), default="True")


# Note: Django defines `FluorescentMarker.imaged_by = ManyToManyField(ImagingChannelType)`
# which would auto-create a `ylm_fluorescentmarker_imaged_by` join table. This
# table does NOT exist on the live dev/prod schema (the M2M migration was never
# applied), so we don't model it. If the API ever needs to traverse imaged_by
# and the table is migrated in, define it as `Table("ylm_fluorescentmarker_imaged_by", ...)`
# with columns id / fluorescentmarker_id / imagingchanneltype_id.


class StrainFluorescentMaker(Base):
    __tablename__ = "ylm_strainfluorescentmaker"

    id: Mapped[int] = mapped_column(primary_key=True)
    strain_id: Mapped[int] = mapped_column(ForeignKey("ylm_strain.id"))
    fluorescentmarker_id: Mapped[int] = mapped_column(ForeignKey("ylm_fluorescentmarker.id"))


class Ingredient(Base):
    __tablename__ = "ylm_ingredient"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(255), unique=True, default="")
    pubchem_id: Mapped[Optional[int]] = mapped_column(unique=True)


class Recipe(Base):
    __tablename__ = "ylm_recipe"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[Optional[str]] = mapped_column(String(255))
    pH: Mapped[Optional[float]] = mapped_column(Float)


class RecipeIngredient(Base):
    __tablename__ = "ylm_recipeingredient"

    id: Mapped[int] = mapped_column(primary_key=True)
    ingredient_id: Mapped[int] = mapped_column(ForeignKey("ylm_ingredient.id"))
    recipe_id: Mapped[int] = mapped_column(ForeignKey("ylm_recipe.id"))
    category: Mapped[str] = mapped_column(String(32), default="misc.")
    concentration: Mapped[Optional[float]] = mapped_column(Float)
    units: Mapped[str] = mapped_column(String(32), default="M")


class Media(Base):
    # Django default table for "Media" model on the live dev/prod schema.
    # Older dump.sql shows "ylm_medium" — that was an earlier Django version's
    # pluralization; the running DB is "ylm_media".
    __tablename__ = "ylm_media"

    id: Mapped[int] = mapped_column(primary_key=True)
    date_made: Mapped[Optional[date]] = mapped_column(Date)
    recipe_id: Mapped[int] = mapped_column(ForeignKey("ylm_recipe.id"))
    creators_initials: Mapped[str] = mapped_column(String(8), default="")
    creators_notes: Mapped[str] = mapped_column(Text, default="")
    measured_pH: Mapped[Optional[float]] = mapped_column(Float)
    alias: Mapped[str] = mapped_column(String(64), default="")


class Culture(Base):
    # Django default table name (no Meta.db_table override, no irregular plural)
    __tablename__ = "ylm_culture"

    id: Mapped[int] = mapped_column(primary_key=True)
    strain_id: Mapped[Optional[int]] = mapped_column(ForeignKey("ylm_strain.id"))
    od600: Mapped[Optional[float]] = mapped_column(Float)
    media_id: Mapped[Optional[int]] = mapped_column(ForeignKey("ylm_media.id"))
    notes: Mapped[str] = mapped_column(Text, default="")
