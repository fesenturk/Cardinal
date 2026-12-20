'use strict'

// prismarine-chunk 1.41 rejects direct biome palettes wider than eight bits.
// Use its existing direct container for widths negotiated by a larger registry.
const BiomeSection = require('prismarine-chunk/src/pc/common/PaletteBiome')
const { DirectPaletteContainer } = require('prismarine-chunk/src/pc/common/PaletteContainer')
const { BIOME_SECTION_VOLUME } = require('prismarine-chunk/src/pc/common/constants')
const original = BiomeSection.read

function readBiome (buffer, registryBits, noSizePrefix) {
  const width = buffer.internalBuffer.readUInt8(buffer.readOffset)
  if (width <= 8 || width > 30 || width > registryBits || width < registryBits - 1) {
    return original.call(this, buffer, registryBits, noSizePrefix)
  }
  buffer.readUInt8()
  const data = new DirectPaletteContainer({ bitsPerValue: width, capacity: BIOME_SECTION_VOLUME, noSizePrefix })
  return new BiomeSection({ data: data.readBuffer(buffer, width), noSizePrefix })
}

function enableCustomBiomes () { BiomeSection.read = readBiome }

module.exports = { enableCustomBiomes, readBiome }
