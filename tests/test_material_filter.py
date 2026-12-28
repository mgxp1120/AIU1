from tools.prepare_training_data import (
    is_color_map,
    is_known_color_swatch_pack,
    safe_archive_name,
)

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

def test_sbs_texture_pack_allowlist_is_narrow_and_excludes_data_maps():
    archive = "SBS_-_Tiny_Texture_Pack_2_-_512x512.zip"
    assert is_known_color_swatch_pack(archive, "512x512/Brick/Brick_01-512x512.png")
    assert is_known_color_swatch_pack(archive, "512x512/Dirt/Dirt_07-512x512.png")
    assert is_known_color_swatch_pack(archive, "512x512/Tile/Tile_13-512x512.png")
    assert is_known_color_swatch_pack(archive, "512x512/Wood/Wood_04-512x512.png")
    assert not is_known_color_swatch_pack(archive, "512x512/Wood/Wood_Normal.png")
    assert not is_known_color_swatch_pack(archive, "512x512/Wood/Wood_Roughness.png")
    assert not is_known_color_swatch_pack(archive, "512x512/Normal/Stone.png")
    assert not is_known_color_swatch_pack("Other_Pack.zip", "512x512/Brick/Brick_01.png")

def test_archive_path_filter_blocks_traversal():
    assert safe_archive_name("folder/texture_Color.png")
    assert not safe_archive_name("../outside.png")
    assert not safe_archive_name("/rooted.png")
