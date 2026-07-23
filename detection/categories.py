# -*- coding: utf-8 -*-
"""Category and type definitions for detected objects.

Ported from C# PointCloudAnalyzer:
  SceneObjects/Categories/ObjectCategory.cs
  SceneObjects/Categories/CategoryTypeMapping.cs
"""


class ObjectCategory:
    """Object category constants."""
    UNBESTIMMT = 'Unbestimmt'
    OL_MASTEN = 'OL_Masten'
    BELEUCHTUNG = 'Beleuchtung'
    ANDERE = 'Andere'

    ALL = [UNBESTIMMT, OL_MASTEN, BELEUCHTUNG, ANDERE]

    # Default for newly detected columns
    DEFAULT = OL_MASTEN


class OL_MastenTyp:
    """Type constants for OL_Masten category."""
    UNBESTIMMT = 'Unbestimmt'
    WINKELMAST = 'Winkelmast'
    GITTERMAST = 'Gittermast'
    UNBENANNT = 'Unbenannt'

    # GTA Gittermasten
    GTA_GITTERMAST_5M = 'GTA_Gittermast_5m'
    GTA_GITTERMAST_M_SOCKEL_DB_DOPPEL_LAMPE = 'GTA_Gittermast_m_Sockel_DB_Doppel_Lampe'
    GTA_GITTERMAST_M_SOCKEL_DB_LAMPE1 = 'GTA_Gittermast_m_Sockel_DB_Lampe1'
    GTA_GITTERMAST_M_SOCKEL_DB_LAMPE2 = 'GTA_Gittermast_m_Sockel_DB_Lampe2'
    GTA_GITTERMAST_M_SOCKEL_DB_LAMPE2_DOPPEL = 'GTA_Gittermast_m_Sockel_DB_Lampe2_doppel'
    GTA_GITTERMAST_M_SOCKEL_DB_LAMPE = 'GTA_Gittermast_m_Sockel_DB_Lampe'
    GTA_GITTERMAST_M_SOCKEL_LAMPE_6ECK = 'GTA_Gittermast_m_Sockel_Lampe_6eck'
    GTA_GITTERMAST_M_SOCKEL_LAMPE_6ECK_DOPPEL = 'GTA_Gittermast_m_Sockel_Lampe_6eck_Doppel'
    GTA_GITTERMAST_M_SOCKEL_PILZLAMPE = 'GTA_Gittermast_m_Sockel_Pilzlampe'
    GTA_OBEN_AUSLEGER_GITTERMAST = 'GTA_Oben_Ausleger_Gittermast'
    GITTER_MAST_ATTRIBUIERT = 'Gitter_Mast_Attribuiert'

    # GTA fBIM Winkelmasten
    GTA_FBIM_WINKELMAST_R22_BEIDS_SOCKEL_AUSL_KURZ_ROHR = (
        'GTA_fBIM_Winkelmast_R22_beidseitig_mooSockel_Ausleger_kurzu_vari_Rohrausleger'
    )
    GTA_FBIM_WINKELMAST_R22_BEIDS_SOCKEL_AUSL_ROHR = (
        'GTA_fBIM_Winkelmast_R22_beidseitig_mooSockel_Auslegeru_vari_Rohrausleger'
    )
    GTA_FBIM_WINKELMAST_R22_BEIDS_SOCKEL_AUSL = (
        'GTA_fBIM_Winkelmast_R22_beidseitig_mooSockeluAusleger'
    )
    GTA_FBIM_WINKELMAST_R22_BEIDS_SOCKEL_AUSL_KURZ = (
        'GTA_fBIM_Winkelmast_R22_beidseitig_mooSockeluAusleger_kurz'
    )
    GTA_FBIM_WINKELMAST_R22_SOCKEL_AUSL = (
        'GTA_fBIM_Winkelmast_R22_mooSockeluAusleger'
    )
    GTA_FBIM_WINKELMAST_R22_SOCKEL_AUSL_KURZ = (
        'GTA_fBIM_Winkelmast_R22_mooSockeluAusleger_kurz'
    )
    FBIM_WINKELMAST_VR_R21_M_FUSS = 'fBIM_Winkelmast_VR_R21_m_Fuß'
    FBIM_WINKELMAST_R22_SOCKEL_GTA_PILZLAMPE = (
        'fBIM_Winkelmast_R22_m_Sockel_GTA_Pilzlampe'
    )

    ALL = [
        UNBESTIMMT,
        WINKELMAST,
        GITTERMAST,
        UNBENANNT,
        GTA_GITTERMAST_5M,
        GTA_GITTERMAST_M_SOCKEL_DB_DOPPEL_LAMPE,
        GTA_GITTERMAST_M_SOCKEL_DB_LAMPE1,
        GTA_GITTERMAST_M_SOCKEL_DB_LAMPE2,
        GTA_GITTERMAST_M_SOCKEL_DB_LAMPE2_DOPPEL,
        GTA_GITTERMAST_M_SOCKEL_DB_LAMPE,
        GTA_GITTERMAST_M_SOCKEL_LAMPE_6ECK,
        GTA_GITTERMAST_M_SOCKEL_LAMPE_6ECK_DOPPEL,
        GTA_GITTERMAST_M_SOCKEL_PILZLAMPE,
        GTA_OBEN_AUSLEGER_GITTERMAST,
        GITTER_MAST_ATTRIBUIERT,
        GTA_FBIM_WINKELMAST_R22_BEIDS_SOCKEL_AUSL_KURZ_ROHR,
        GTA_FBIM_WINKELMAST_R22_BEIDS_SOCKEL_AUSL_ROHR,
        GTA_FBIM_WINKELMAST_R22_BEIDS_SOCKEL_AUSL,
        GTA_FBIM_WINKELMAST_R22_BEIDS_SOCKEL_AUSL_KURZ,
        GTA_FBIM_WINKELMAST_R22_SOCKEL_AUSL,
        GTA_FBIM_WINKELMAST_R22_SOCKEL_AUSL_KURZ,
        FBIM_WINKELMAST_VR_R21_M_FUSS,
        FBIM_WINKELMAST_R22_SOCKEL_GTA_PILZLAMPE,
    ]

    DEFAULT = UNBESTIMMT


class BeleuchtungTyp:
    """Type constants for Beleuchtung category."""
    UNBESTIMMT = 'Unbestimmt'
    LAMPE_EINSEITIG = 'Lampe_einseitig'
    LAMPE_BEIDSEITIG = 'Lampe_beidseitig'

    ALL = [UNBESTIMMT, LAMPE_EINSEITIG, LAMPE_BEIDSEITIG]

    DEFAULT = UNBESTIMMT


# Maps category → list of valid type values
CATEGORY_TYPE_MAP = {
    ObjectCategory.UNBESTIMMT: [],
    ObjectCategory.OL_MASTEN: OL_MastenTyp.ALL,
    ObjectCategory.BELEUCHTUNG: BeleuchtungTyp.ALL,
    ObjectCategory.ANDERE: [],
}

# All type values across all categories (for ValueMap dropdown)
ALL_TYPES = (
    [OL_MastenTyp.UNBESTIMMT]
    + [t for t in OL_MastenTyp.ALL if t != OL_MastenTyp.UNBESTIMMT]
    + [t for t in BeleuchtungTyp.ALL if t != BeleuchtungTyp.UNBESTIMMT]
)
