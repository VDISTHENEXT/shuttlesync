(function(root){
  "use strict";
  function classify(model, shotNumber, shotType, playerZone, opponentZone){
    if(!Number.isInteger(shotNumber) || shotNumber<1 || shotNumber>65) throw new Error("Enter a shot number from 1 to 65.");
    const entered=[shotType,playerZone,opponentZone];
    const features=[(shotNumber-model.mean[0])/model.scale[0]];
    model.categories.forEach((choices,i)=>{
      if(!choices.includes(entered[i])) throw new Error("Select a category known to the training data.");
      choices.forEach(c=>features.push(c===entered[i]?1:0));
    });
    const logits=model.coefficients.map((weights,i)=>weights.reduce((z,w,j)=>z+w*features[j], model.intercept[i]));
    const shift=Math.max(...logits);
    const exp=logits.map(x=>Math.exp(x-shift));
    const sum=exp.reduce((a,b)=>a+b,0);
    const scores=exp.map(x=>x/sum);
    const index=logits.indexOf(shift);
    return {className:model.classes[index],scores,logits};
  }
  root.ShuttleInference={classify};
  if(typeof module!=="undefined") module.exports={classify};
})(globalThis);
