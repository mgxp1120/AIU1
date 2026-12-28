from tools.prepare_training_data import is_color_map, safe_archive_name

PACK = "SBS_-_Tiny_Texture_Pack_2_-_512x512.zip"

def test_material_filter_keeps_color_maps_and_rejects_data_maps():
    assert is_color_map("Bark001_4K_Color.jpg", False)
    assert is_color_map("T_Ground_Albedo_2K.png", False)
    assert is_color_map("Leaf_diffuse.png", False)
    assert not is_color_map("Bark001_NormalGL.jpg", False)
    assert not is_color_map("Bark_Roughness.jpg", False)
    assert not is_color_map("Ground_ORM.png", False)
    assert not is_color_map("Tree_Height.exr", False)
    assert not is_color_map("unknown_texture.png", False)
    assert is_color_map("unknown_texture.png", True)

def test_tiny_texture_pack_allows_only_material_color_folders():
    for folder in ("Elements", "Metal", "Plaster", "Stone"):
        assert is_color_map(f"512x512/{folder}/material_01.png", False, PACK)
    for folder in ("Normal", "Roughness", "Height", "AO", "Metalness", "Other"):
        assert not is_color_map(f"512x512/{folder}/material_01.png", False, PACK)
    assert not is_color_map("512x512/Elements/metalness.png", False, PACK)
    assert not is_color_map("512x512/Elements/roughness.png", False, PACK)
    assert not is_color_map("512x512/Metal/normal_map.png", False, PACK)
    assert not is_color_map("512x512/Elements/material_01.png", False, "another_archive.zip")

def test_archive_path_filter_blocks_traversal():
    assert safe_archive_name("folder/texture_Color.png")
    assert not safe_archive_name("../outside.png")
    assert not safe_archive_name("/rooted.png")
