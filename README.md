# Simple Bevel

A Blender add-on that adds **bevels by shader**, made for baking normal maps. The mesh stays as it is. When it looks right, one button bakes the normals and saves them as 16-bit TIFF.

| Bevel groups | Flat edges |
| :---: | :---: |
| [![An exhaust is put into a bevel group and no longer blends into the fuselage](images/01_bevel_groups.gif)](images/01_bevel_groups.gif) | [![The open edges of a cowling are selected and rounded with Flat Edge](images/02_flat_edges.gif)](images/02_flat_edges.gif) |
| Put a part into a group and it no longer blends into the rest, inside the same object | Open edges of sheets without thickness get a bevel, too |
| **Width where parts meet** | **A wing: group and flat edges** |
| [![The border edges of a sensor casing get a width, and the chamfer at the fuselage grows with it](images/03_width_where_parts_meet.gif)](images/03_width_where_parts_meet.gif) | [![A wing is put into a bevel group, then its border is rounded with Flat Edge](images/04_wing.gif)](images/04_wing.gif) |
| The chamfer between two parts takes the width of the edges next to it | The wing gets a group of its own, then its open border becomes a flat edge |

- **Width per edge.** Select edges and set their width. *Show Bevels* colours them from blue (narrow) to red (wide).
- **Chamfers where parts meet.** Parts that cross or touch get a chamfer along the line between them, like a weld.
- **Nothing from behind.** What lies behind a surface never shows up on it.
- **One switch.** *Bevel Mode* adds the bevel and takes it away again. Materials, modifiers and meshes are back as they were, and your settings stay in the `.blend`.
- **Cycles and Eevee.** The bevel is calculated, not sampled, so there is no grain.
- **Bake button.** Set the resolution and press *Bake Normals*: a 32-bit float image for each material, and a 16-bit TIFF copy next to the `.blend`.

**Version:** 1.3.0 · **Blender:** 3.6 LTS to 5.3 · **License:** GPL-3.0-or-later

---

## Contents

- [Why not the Bevel node](#why-not-the-bevel-node)
- [Installation](#installation)
- [Use](#use)
- [Baking](#baking)
- [Bevel groups](#bevel-groups)
- [Flat edges](#flat-edges)
- [Width where parts meet](#width-where-parts-meet)
- [The panel](#the-panel)
- [How it works](#how-it-works)
- [Verification](#verification)
- [Limitations](#limitations)
- [Changelog](#changelog)
- [License](#license)

---

## Why not the Bevel node

The *Bevel* node of Cycles averages all surfaces of the object that it finds inside a sphere around the shaded point. On a game asset built from many parts that causes trouble.

### It picks up what is behind the surface

| Bevel node | Simple Bevel |
| :---: | :---: |
| [![A thin plate with ribs behind it: the ribs show on the front](images/05a_behind_ribs_bevel_node.jpg)](images/05a_behind_ribs_bevel_node.jpg) | [![The same plate: the front is clean](images/05a_behind_ribs_simple_bevel.jpg)](images/05a_behind_ribs_simple_bevel.jpg) |
| The ribs behind the plate show on its front | The front stays clean: a chamfer only runs over the surface its edge belongs to |
| [![A ring with spokes on a helicopter: the spokes show as dents and lumps on the ring](images/05b_behind_ring_bevel_node.jpg)](images/05b_behind_ring_bevel_node.jpg) | [![The same ring: it is smooth](images/05b_behind_ring_simple_bevel.jpg)](images/05b_behind_ring_simple_bevel.jpg) |
| On a helicopter: the spokes inside this ring show as dents on its outside | The ring stays smooth |
| [![A panel in a cockpit: the edges of a box behind it show on the front](images/05c_behind_panel_bevel_node.jpg)](images/05c_behind_panel_bevel_node.jpg) | [![The same panel: the front is clean](images/05c_behind_panel_simple_bevel.jpg)](images/05c_behind_panel_simple_bevel.jpg) |
| A box behind this cockpit panel shows on the front | The panel stays clean |

### It can't keep parts of one object apart

| Bevel node | Simple Bevel |
| :---: | :---: |
| [![A box and a cylinder on a plate, all in one object: both blend into the plate](images/06_one_object_bevel_node.jpg)](images/06_one_object_bevel_node.jpg) | [![The same object: the box stays separate, the cylinder blends into the plate](images/06_one_object_simple_bevel.jpg)](images/06_one_object_simple_bevel.jpg) |
| Everything in the object blends together. To stop it, you have to split the object | The box is in a *bevel group* and stays separate. It is still the same object |

### It has one width

| Bevel node | Simple Bevel |
| :---: | :---: |
| [![A block with small bars and pins: the small parts look melted](images/07_width_bevel_node.jpg)](images/07_width_bevel_node.jpg) | [![The same block: wide chamfers on the block, narrow ones on the small parts](images/07_width_simple_bevel.jpg)](images/07_width_simple_bevel.jpg) |
| One radius for the whole material, unless you paint a mask. Small parts melt | A width per edge: wide on the block, narrow on the small parts |

### It leaves open edges hard

| Bevel node | Simple Bevel |
| :---: | :---: |
| [![A curved sheet without thickness: its edges are hard](images/08_open_edges_bevel_node.jpg)](images/08_open_edges_bevel_node.jpg) | [![The same sheet with rounded edges](images/08_open_edges_simple_bevel.jpg)](images/08_open_edges_simple_bevel.jpg) |
| A sheet without thickness gets no bevel | *Flat Edge* rounds the border and the cut-out |

### It is grainy

| Bevel node | Simple Bevel |
| :---: | :---: |
| [![Close-up with grain along the edges](images/09_grain_bevel_node.jpg)](images/09_grain_bevel_node.jpg) | [![The same close-up without grain](images/09_grain_simple_bevel.jpg)](images/09_grain_simple_bevel.jpg) |
| It averages random samples: here 4 in the node, which is the default, and 4 in the render | It is calculated. The render has 4 samples here, too |

The Bevel node also works in Cycles only. Simple Bevel looks the same in Eevee, so you can set everything up in *Material Preview*.

---

## Installation

Download `simple_bevel-1.3.0.zip` from the [latest release](https://github.com/IuriiKruglov/SimpleBevel/releases/latest), under *Assets*, and don't unpack it. The same file works in every supported version. The *Source code* archives there are the repository itself, not an add-on Blender can install.

**Blender 4.2 and later (4.5, 5.x)**

1. Open *Edit → Preferences → Add-ons*.
2. Click the drop-down arrow (⌄) in the top-right corner and choose **Install from Disk…**
3. Select the `.zip` and make sure **Simple Bevel** is enabled.

**Blender 3.6 – 4.1**

1. Open *Edit → Preferences → Add-ons* and click **Install…**
2. Select the `.zip`, then tick the checkbox next to **Material: Simple Bevel**.

The add-on is in the 3D Viewport's sidebar (**N**), on the **Simple Bevel** tab.

**Updating.** Install the new file the same way. Files saved with an older version open as they are, also with Bevel Mode on.

---

## Use

1. Select the objects of your asset and press **Bevel Mode**. Every sharp edge gets the default *Width*. Watch it in *Material Preview* or *Rendered*.
2. In Edit Mode, select edges and set their **Width**. *Default* takes it back, *No Bevel* keeps the edges sharp.
3. Set the resolution and press **Bake Normals**. More about that under [Baking](#baking).
4. Press **Bevel Mode** again. Everything is back as it was. Widths, flat edges and groups stay in the `.blend`, and the next time you switch it on they are there again.

While the mode is on:

- you can go on modelling, the bevel follows;
- a normal map that is plugged into the shader stays, the bevel goes on top of it. A stock *Bevel* node that is plugged in is bypassed.

---

## Baking

![The Bake section of the panel](images/10_bake_panel.png)

*Bake Normals* bakes all objects that are in Bevel Mode, with Cycles:

- Each material gets an image of its own, with the name of the material: *Width* × *Height*, 32-bit float, *Non-Color*. Objects with the same material share it.
- A copy of each image is saved next to the `.blend`, as `<material>.tif`: RGB, 16 bit, no compression, *Non-Color*.
- *Samples* only counts for this bake, the render keeps its own. The bevel has no noise, so 16 are enough for a 4096 map. Small maps gain from more.
- The normal space and the width of the margin are those in *Render Properties → Bake*. The UV map is the active one of each object.

The status bar shows how far it is, and **Esc** stops it. A file that is already there is only replaced without a question if this button has made it. Objects that are hidden or have no UV map or material are left out, and the panel says so.

The margin is added when all objects are done. Blender's own bake adds it after each object, and where several objects share one image it overwrites the neighbours that are closer than the margin.

You can also bake by hand: bake type *Normal*, with your target image active in the material.

---

## Bevel groups

Where parts of an object run into each other, the line between them gets a chamfer, like a weld. If two parts should look separate, put one of them into a bevel group. It is then bevelled as if the rest of the asset wasn't there, even where the rest covers or touches it.

1. In Edit Mode, select the part (**L** picks everything that is linked).
2. Add a group with **+**, or choose one, and press **Assign**.

A group can hold parts of several objects. Parts of the same group still get a chamfer where they meet, also when they are different objects, and that has a switch and a width of its own under *Crossings*. Without a group, different objects leave each other alone.

---

## Flat edges

An open edge of a sheet without thickness has no second face, so there is nothing to round. **Flat Edge** rounds it as if the sheet had a side there.

Select the open edges in Edit Mode and tick **Flat Edge**. Where such an edge lies on another part or is sunk into it, the chamfer between the two counts instead. To round the edge there as well, put the part into a bevel group.

---

## Width where parts meet

*Crossings* sets one width for all lines where parts meet. To change a single one, set the width of the edges next to it: the edges of the part that end inside the other one. *No Bevel* on these edges takes the chamfer away.

In the recording at the top, the border edges of a sensor casing go from 0.02 to 0.05 m, and the chamfer between the casing and the fuselage grows with them.

---

## The panel

| Setting | Meaning |
|---|---|
| **Bevel Mode** | Adds the temporary bevel to the selected objects, and to everything that shares a bevel group with them. With nothing selected, it takes the objects from last time. Off: puts everything back |
| **N Objects**, **+**, **−** | Object Mode: select the objects that take part, add the selected ones, take them out |
| **Width** | Bevel width of every sharp edge without a width of its own, measured on each side of the edge |
| **Crossings** | Chamfer where parts of one object cross or touch, and its width |
| **Min Angle** | Sharp edges flatter than this get no bevel. Smooth shaded edges never do |
| **Softness** | 0 is a round arc, 1 fades in slowly like the Bevel node |
| **Selected Edges** | Edit Mode: *Width*, *Flat Edge*, *Default* and *No Bevel* for the selected edges |
| **Bevel Groups** | The list of groups, with *Assign*, *Remove*, *Select* and *Deselect* for the selected faces or objects |
| **Show Bevels** | Colours the bevelled edges in the viewport from blue (the narrowest) to red (the widest), on request also the lines where parts meet |
| **Bake** | *Width*, *Height* and *Samples* of the baked images, and **Bake Normals** |

---

## How it works

The add-on reads the finished mesh, modifiers included. It collects the sharp edges and the lines where parts cross or touch, works out which faces each of them may shade, and stores the result in a small data image. A node group in front of every shader's *Normal* input looks up the lines near the shaded point and tilts the normal towards the surface on the other side. A small Geometry Nodes modifier numbers the faces for it.

All of this is temporary. While Bevel Mode is off, the file only keeps your widths, flat edges and groups.

---

## Verification

| Check | Result |
|---|---|
| Test suites | Eleven suites: panel and restoring, groups, groups over several objects, corners, widths where parts meet, stress, broken meshes, data layout, edges that run together, the spots that were fixed in 1.2.0, and the bake button. All pass on 3.6.23, 4.0.2, 4.2.23, 4.5.18, 5.0.1, 5.2.6 and 5.3.1 |
| Switching off | A helicopter with 27 objects: modifiers, materials with their node links, mesh attributes and images are exactly as before |
| Bevel groups | 40 parts of the fuselage in groups of their own: at 139,909 points the shading is the same as with each part alone |
| Eevee against Cycles | The same normals on a test scene: 99 % of the pixels differ by less than 0.002 (4.2, 4.5 and 5.2) |
| Bake button | On the helicopter, 27 objects in one image: the same numbers as a bake by hand, texel by texel. Blender, OpenCV and tifffile read the TIFF, with the numbers of the image rounded to 16 bit |
| Samples | 16 against 256, on a part of the fuselage at the density of a 4096 map: 99 % of the texels differ by less than 1.5 of 255 |
| Baking time, 1024 × 1024, 4 samples, two CPU cores | The fuselage with 9,058 triangles: 11 s. With the Bevel node (64 samples): 34 s |
| Changing the width, two CPU cores | 0.9 s on the same fuselage |

The tests ran on Linux and on the CPU, in Blender 3.6 and 4.0 also with a window. The recordings on this page were made in Blender 5.2 on Windows, before the bake button was added.

---

## Limitations

- **Only the shading changes.** The silhouette keeps its corners, as with every normal map.
- **Smooth shading stays as it is.** The facets of a round part with few segments are not smoothed. The Bevel node does that within its radius.
- **Linked objects** from other files can't be bevelled. Make them local first.
- **Viewport and render have to show the same mesh.** If a modifier has different settings for the two, the panel says so.
- ***Simplify → Texture Limit*** in the render settings would shrink the data image. The panel warns about that, too.
- **Two copies of a part in exactly the same place** disturb each other's chamfers. Delete the duplicate.
- **Very crowded spots:** up to 16 lines count for one point. Where more of them overlap, the least important ones are left out.
- **Not tested:** bakes on the GPU, macOS, and Blender 4.1, 4.3, 4.4 and 5.1.

---

## Changelog

| Version | Changes |
|---|---|
| **1.3.0** | **Bake Normals:** bakes the objects in Bevel Mode into a 32-bit float image for each material and saves a 16-bit TIFF copy next to the `.blend`. The warning about *Simplify → Texture Limit* works in Blender 5 as well |
| **1.2.0** | Chamfers where parts meet no longer break off at tips, at borders that lie on another part, or where a third part covers one end of the line. Borders that lift off slowly fade out evenly instead of in steps. No more notches and bright spots where a smooth surface comes back to an edge or a ledge runs out. *Flat Edge* gives way where the edge lies on another part. Links to this repository in the add-on's entry in the Preferences. First public release |
| **1.1.1** | Two edges that run together at a small angle get one normal bevel |
| **1.1.0** | The edges next to a line where parts meet set its width. No more gaps in the chamfer of parts in a group of their own |
| **1.0.0** | First version |

---

## License

GPL-3.0-or-later. See [LICENSE](https://github.com/IuriiKruglov/SimpleBevel/blob/main/LICENSE).

Made by Iurii Kruglov and Claude (Anthropic).

Blender is a registered trademark of the Blender Foundation. This project is not affiliated with or endorsed by the Blender Foundation.
