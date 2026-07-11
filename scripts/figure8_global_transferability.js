/********************************************************************
 Figure 8 | Global environmental similarity to East African
 water-limited open vegetation, 2001-2020

 Run in the Google Earth Engine JavaScript Code Editor.
 The output is an environmental-similarity map, not a map of global
 EQI trends or a causal attribution map.
********************************************************************/

var START_YEAR = 2001;
var END_YEAR = 2020;
var SCALE = 5000;
var REGION = ee.Geometry.Rectangle([-180, -60, 180, 85], null, false);

// East African reference domain used in the manuscript.
var countries = ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017');
var eastAfrica = countries.filter(ee.Filter.inList('country_na', [
  'Kenya', 'Tanzania', 'Uganda', 'Rwanda', 'Burundi', 'Ethiopia',
  'South Sudan', 'Somalia', 'Eritrea', 'Djibouti', 'Congo (Kinshasa)'
]));
var eastAfricaGeom = eastAfrica.geometry();

// Open vegetation is the modal 2001-2020 IGBP shrubland, savanna, or grassland class.
var landCover = ee.ImageCollection('MODIS/061/MCD12Q1')
  .filterDate(START_YEAR + '-01-01', (END_YEAR + 1) + '-01-01')
  .select('LC_Type1')
  .mode();
var openVegetation = landCover.remap([6, 7, 8, 9, 10], [1, 1, 1, 1, 1], 0).eq(1);
var land = landCover.neq(17);

// TerraClimate precipitation, PET and mean temperature.
var years = ee.List.sequence(START_YEAR, END_YEAR);
var climate = ee.ImageCollection('IDAHO_EPSCOR/TERRACLIMATE')
  .filterDate(START_YEAR + '-01-01', (END_YEAR + 1) + '-01-01');
var annualClimate = ee.ImageCollection.fromImages(years.map(function(year) {
  var start = ee.Date.fromYMD(year, 1, 1);
  var annual = climate.filterDate(start, start.advance(1, 'year'));
  var precipitation = annual.select('pr').sum().rename('precip_mm');
  var pet = annual.select('pet').sum().multiply(0.1).rename('pet_mm');
  var temperature = annual.map(function(image) {
    return image.select('tmmn').add(image.select('tmmx')).multiply(0.05)
      .rename('temp_c');
  }).mean();
  return precipitation.addBands(pet).addBands(temperature)
    .set('system:time_start', start.millis());
}));

var precipitationMean = annualClimate.select('precip_mm').mean().rename('precip_mm');
var petMean = annualClimate.select('pet_mm').mean().rename('pet_mm');
var temperatureMean = annualClimate.select('temp_c').mean().rename('temp_c');
var aridityIndex = precipitationMean.divide(petMean).rename('aridity_index');

// Precipitation seasonality is the CV of the 12 monthly 2001-2020 climatologies.
var months = ee.List.sequence(1, 12);
var monthlyClimatology = ee.ImageCollection.fromImages(months.map(function(month) {
  return climate.filter(ee.Filter.calendarRange(month, month, 'month'))
    .select('pr').mean().rename('pr');
}));
var precipitationSeasonality = monthlyClimatology.reduce(ee.Reducer.stdDev())
  .divide(monthlyClimatology.reduce(ee.Reducer.mean()))
  .multiply(100).rename('precip_seasonality');

var gppMean = ee.ImageCollection('MODIS/061/MOD17A3HGF')
  .filterDate(START_YEAR + '-01-01', (END_YEAR + 1) + '-01-01')
  .select('Gpp').map(function(image) {
    return image.multiply(0.0001).rename('gpp_kgC_m2_yr');
  }).mean().rename('gpp_kgC_m2_yr');
var laiMean = ee.ImageCollection('MODIS/061/MOD15A2H')
  .filterDate(START_YEAR + '-01-01', (END_YEAR + 1) + '-01-01')
  .select('Lai_500m').map(function(image) {
    return image.multiply(0.1).rename('lai');
  }).mean().rename('lai');

var featureBands = [
  'aridity_index', 'precip_seasonality', 'precip_mm', 'temp_c',
  'gpp_kgC_m2_yr', 'lai'
];
var environment = aridityIndex.addBands(precipitationSeasonality)
  .addBands(precipitationMean).addBands(temperatureMean)
  .addBands(gppMean).addBands(laiMean)
  .updateMask(land).updateMask(petMean.gt(0));

// Reference systems: East African water-limited open vegetation (AI = 0.05-0.65).
var strictWaterLimited = aridityIndex.gte(0.05).and(aridityIndex.lte(0.65));
var broadWaterLimited = aridityIndex.gte(0.05).and(aridityIndex.lte(0.80));
var referenceMask = openVegetation.and(strictWaterLimited).clip(eastAfricaGeom);
var referenceEnvironment = environment.updateMask(referenceMask);
var referenceMean = referenceEnvironment.reduceRegion({
  reducer: ee.Reducer.mean(), geometry: eastAfricaGeom, scale: SCALE,
  maxPixels: 1e13, tileScale: 4
});
var referenceSD = referenceEnvironment.reduceRegion({
  reducer: ee.Reducer.stdDev(), geometry: eastAfricaGeom, scale: SCALE,
  maxPixels: 1e13, tileScale: 4
});

function standardizedSquaredDistance(band) {
  var mean = ee.Number(referenceMean.get(band));
  var sd = ee.Number(referenceSD.get(band));
  sd = ee.Number(ee.Algorithms.If(sd.eq(0), 1, sd));
  return environment.select(band).subtract(mean).divide(sd).pow(2);
}

var distanceSum = ee.Image(0);
featureBands.forEach(function(band) {
  distanceSum = distanceSum.add(standardizedSquaredDistance(band));
});
var standardizedDistance = distanceSum.divide(featureBands.length).sqrt()
  .rename('standardized_environmental_distance').updateMask(openVegetation);
var similarity = standardizedDistance.multiply(-1).exp()
  .rename('environmental_similarity_score').updateMask(openVegetation);

// Screening classes for follow-up analyses. The manuscript figure displays similarity.
var high = openVegetation.and(strictWaterLimited).and(standardizedDistance.lte(1));
var conditional = openVegetation.and(broadWaterLimited)
  .and(standardizedDistance.gt(1)).and(standardizedDistance.lte(2))
  .and(high.not());
var low = openVegetation.and(high.not()).and(conditional.not());
var transferabilityClass = ee.Image(0).updateMask(land)
  .where(low, 1).where(conditional, 2).where(high, 3)
  .rename('transferability_class').toByte();

Map.centerObject(eastAfrica, 3);
Map.addLayer(eastAfrica.style({color: '000000', fillColor: '00000000', width: 1}), {},
  'East Africa reference');
Map.addLayer(similarity, {
  min: 0, max: 0.9,
  palette: ['2ca25f', 'fee08b', 'f46d43', 'd73027']
}, 'Environmental similarity to East African open vegetation');

Export.image.toDrive({
  image: similarity.toFloat(),
  description: 'Figure8_global_environmental_similarity_2001_2020',
  folder: 'GEE_EarthFuture_Figure8',
  fileNamePrefix: 'Figure8_global_environmental_similarity_2001_2020',
  region: REGION, scale: SCALE, crs: 'EPSG:4326', maxPixels: 1e13
});
Export.image.toDrive({
  image: transferabilityClass,
  description: 'Figure8_transferability_screening_classes_2001_2020',
  folder: 'GEE_EarthFuture_Figure8',
  fileNamePrefix: 'Figure8_transferability_screening_classes_2001_2020',
  region: REGION, scale: SCALE, crs: 'EPSG:4326', maxPixels: 1e13
});
